using System.Numerics.Tensors;

namespace MintPlayer.AI.ReinforcementLearning.Core.Numerics;

// Operations on images for networks that are trained with labels (PLAN M76, issue #69). Images are [N, C·H·W], as in
// TensorConv.cs. They calculate here and not through IComputeBackend: on a GPU such a network runs as a whole
// (DeviceGraphTrainer), and one operation at a time would only copy. The work is divided so that every sum is made by
// one thread in a fixed order, so the result does not depend on the number of processors.
public sealed partial class Tensor
{
    /// <summary>
    /// A 1x1 convolution: [N, inC·P] → [N, outC·P] for P pixels, weight [inC, outC], bias [outC]. The same outcome as
    /// <c>Conv2D</c> with a 1x1 filter up to rounding, without first copying the image. <c>Conv2D</c> does not switch to it by itself: the
    /// order of the sums differs, and that would change the chess net.
    /// </summary>
    /// <param name="bias">Null for none. The layers around an attention usually have none.</param>
    public Tensor Conv1x1(Tensor weight, Tensor? bias, int inC, int outC)
    {
        CheckRank2(this);
        if (inC < 1 || Cols % inC != 0) throw new ArgumentException($"Conv1x1 input cols {Cols} are not a multiple of {inC} channels.");
        if (weight.Rows != inC || weight.Cols != outC) throw new ArgumentException($"Conv1x1 weight must be [{inC},{outC}], got [{weight.Rows},{weight.Cols}].");
        if (bias is not null && bias.Length != outC) throw new ArgumentException($"Conv1x1 bias length {bias.Length} != outC {outC}.");
        Tensor[] parents = bias is null ? [this, weight] : [this, weight, bias];
        int n = Rows, pixels = Cols / inC;
        var op = new ConvOp(new Conv2DShape(inC, 1, pixels, outC, 1, 1), Depthwise: false);
        if (WithoutNumbers([n, outC * pixels], parents, op) is { } recorded) return recorded;
        float[] x = Data, w = weight.Data;

        var data = new float[checked(n * outC * pixels)];
        Parallel.For(0, n * outC, i =>
        {
            int img = i / outC, oc = i % outC;
            var row = data.AsSpan(i * pixels, pixels);
            if (bias is not null) row.Fill(bias.Data[oc]);
            for (int ic = 0; ic < inC; ic++)
                TensorPrimitives.MultiplyAdd(x.AsSpan((img * inC + ic) * pixels, pixels), w[ic * outC + oc], row, row);
        });

        return MakeResult(data, [n, outC * pixels], parents, result => () =>
        {
            var d = result.Grad!;
            if (weight.NeedsGrad)
            {
                weight.EnsureGrad();
                Parallel.For(0, inC * outC, i =>
                {
                    int ic = i / outC, oc = i % outC;
                    double sum = 0;
                    for (int img = 0; img < n; img++)
                        sum += TensorPrimitives.Dot<float>(x.AsSpan((img * inC + ic) * pixels, pixels), d.AsSpan((img * outC + oc) * pixels, pixels));
                    weight.Grad![i] += (float)sum;
                });
            }
            if (bias is not null) AccumulateChannelSums(bias, d, n, outC, pixels);
            if (NeedsGrad)
            {
                EnsureGrad();
                Parallel.For(0, n * inC, i =>
                {
                    int img = i / inC, ic = i % inC;
                    var row = Grad!.AsSpan(i * pixels, pixels);
                    for (int oc = 0; oc < outC; oc++)
                        TensorPrimitives.MultiplyAdd(d.AsSpan((img * outC + oc) * pixels, pixels), w[ic * outC + oc], row, row);
                });
            }
        }, op);
    }

    /// <summary>
    /// A convolution with one filter per channel (PyTorch's <c>groups = channels</c>): weight [C, kH·kW], bias [C].
    /// <paramref name="shape"/> has the same number of channels in and out.
    /// </summary>
    public Tensor DepthwiseConv2D(Tensor weight, Tensor bias, Conv2DShape shape)
    {
        CheckRank2(this);
        shape.Validate(nameof(DepthwiseConv2D));
        var g = shape;
        int n = Rows, channels = g.InC, taps = g.KH * g.KW, outH = g.OutH, outW = g.OutW, inPixels = g.InH * g.InW, outPixels = outH * outW;
        if (g.OutC != channels) throw new ArgumentException($"DepthwiseConv2D keeps the number of channels, got {channels} and {g.OutC}.");
        if (Cols != channels * inPixels) throw new ArgumentException($"DepthwiseConv2D input cols {Cols} != C·inH·inW = {channels * inPixels}.");
        if (weight.Rows != channels || weight.Cols != taps) throw new ArgumentException($"DepthwiseConv2D weight must be [{channels},{taps}], got [{weight.Rows},{weight.Cols}].");
        if (bias.Length != channels) throw new ArgumentException($"DepthwiseConv2D bias length {bias.Length} != {channels} channels.");
        if (WithoutNumbers([n, channels * outPixels], [this, weight, bias], new ConvOp(shape, Depthwise: true)) is { } recorded) return recorded;
        float[] x = Data, w = weight.Data;

        // For one tap and one row of the output: which columns have their input inside the image.
        (int From, int To) Columns(int kw)
        {
            int shift = kw * g.DilationW - g.PadW; // input column = output column · stride + shift
            int from = shift >= 0 ? 0 : (-shift + g.StrideW - 1) / g.StrideW;
            int last = g.InW - 1 - shift;
            return (from, last < 0 ? 0 : Math.Min(outW, last / g.StrideW + 1));
        }

        // Every pair of an output and the input it reads, a row at a time: (tap, output start, input start, length).
        void EachRow(Action<int, int, int, int> visit)
        {
            for (int kh = 0; kh < g.KH; kh++)
                for (int oh = 0; oh < outH; oh++)
                {
                    int ih = oh * g.StrideH - g.PadH + kh * g.DilationH;
                    if (ih < 0 || ih >= g.InH) continue;
                    for (int kw = 0; kw < g.KW; kw++)
                    {
                        var (from, to) = Columns(kw);
                        if (from < to) visit(kh * g.KW + kw, oh * outW + from, ih * g.InW + from * g.StrideW - g.PadW + kw * g.DilationW, to - from);
                    }
                }
        }

        var data = new float[checked(n * channels * outPixels)];
        Parallel.For(0, n * channels, i =>
        {
            int c = i % channels, inAt = i * inPixels, outAt = i * outPixels;
            Array.Fill(data, bias.Data[c], outAt, outPixels);
            EachRow((tap, to, from, length) =>
            {
                float f = w[c * taps + tap];
                if (g.StrideW == 1)
                {
                    var row = data.AsSpan(outAt + to, length);
                    TensorPrimitives.MultiplyAdd(x.AsSpan(inAt + from, length), f, row, row);
                }
                else
                    for (int j = 0; j < length; j++) data[outAt + to + j] += f * x[inAt + from + j * g.StrideW];
            });
        });

        return MakeResult(data, [n, channels * outPixels], [this, weight, bias], result => () =>
        {
            var d = result.Grad!;
            if (weight.NeedsGrad)
            {
                weight.EnsureGrad();
                Parallel.For(0, channels, c =>
                {
                    var sums = new double[taps];
                    for (int img = 0; img < n; img++)
                    {
                        int inAt = (img * channels + c) * inPixels, outAt = (img * channels + c) * outPixels;
                        EachRow((tap, to, from, length) =>
                        {
                            if (g.StrideW == 1) sums[tap] += TensorPrimitives.Dot<float>(d.AsSpan(outAt + to, length), x.AsSpan(inAt + from, length));
                            else
                                for (int j = 0; j < length; j++) sums[tap] += d[outAt + to + j] * x[inAt + from + j * g.StrideW];
                        });
                    }
                    for (int tap = 0; tap < taps; tap++) weight.Grad![c * taps + tap] += (float)sums[tap];
                });
            }
            AccumulateChannelSums(bias, d, n, channels, outPixels);
            if (NeedsGrad)
            {
                EnsureGrad();
                Parallel.For(0, n * channels, i =>
                {
                    int c = i % channels, inAt = i * inPixels, outAt = i * outPixels;
                    EachRow((tap, to, from, length) =>
                    {
                        float f = w[c * taps + tap];
                        if (g.StrideW == 1)
                        {
                            var row = Grad!.AsSpan(inAt + from, length);
                            TensorPrimitives.MultiplyAdd(d.AsSpan(outAt + to, length), f, row, row);
                        }
                        else
                            for (int j = 0; j < length; j++) Grad![inAt + from + j * g.StrideW] += f * d[outAt + to + j];
                    });
                });
            }
        }, new ConvOp(shape, Depthwise: true));
    }

    /// <summary>
    /// Batch normalization per channel over [N, C·P], as PyTorch's <c>BatchNorm2d</c>. In training it normalizes with
    /// the mean and the (biased) variance of the batch and moves the running statistics towards them, the variance as
    /// the unbiased one; otherwise it normalizes with the running statistics. <paramref name="gamma"/>,
    /// <paramref name="beta"/> and the statistics are [C].
    /// </summary>
    public Tensor BatchNorm2D(Tensor gamma, Tensor beta, Tensor runningMean, Tensor runningVariance, bool training,
        float momentum = 0.1f, float eps = 1e-5f)
    {
        CheckRank2(this);
        int n = Rows, channels = gamma.Length;
        if (beta.Length != channels || runningMean.Length != channels || runningVariance.Length != channels || Cols % channels != 0)
            throw new ArgumentException($"BatchNorm2D: {Cols} columns, gamma {channels}, beta {beta.Length}, statistics {runningMean.Length} and {runningVariance.Length} do not belong together.");
        int pixels = Cols / channels;
        long count = (long)n * pixels;
        if (training && count < 2) throw new ArgumentException("BatchNorm2D needs more than one value per channel to train.");
        if (WithoutNumbers(Shape, [this, gamma, beta], new BatchNormOp(channels, pixels, eps, momentum, training, runningMean, runningVariance)) is { } recorded) return recorded;
        var x = Data;

        var data = new float[Length];
        var normalized = new float[Length];
        var invStd = new float[channels];
        Parallel.For(0, channels, c =>
        {
            double mean = runningMean.Data[c], variance = runningVariance.Data[c];
            if (training)
            {
                double sum = 0, squares = 0;
                for (int img = 0; img < n; img++) sum += SumOf(x.AsSpan((img * channels + c) * pixels, pixels));
                mean = sum / count;
                for (int img = 0; img < n; img++)
                    foreach (float v in x.AsSpan((img * channels + c) * pixels, pixels)) squares += (v - mean) * (v - mean);
                variance = squares / count;
                runningMean.Data[c] = (float)((1 - momentum) * runningMean.Data[c] + momentum * mean);
                runningVariance.Data[c] = (float)((1 - momentum) * runningVariance.Data[c] + momentum * squares / (count - 1));
            }
            float inv = invStd[c] = (float)(1 / Math.Sqrt(variance + eps)), m = (float)mean, scale = gamma.Data[c], shift = beta.Data[c];
            for (int img = 0; img < n; img++)
                for (int i = (img * channels + c) * pixels, end = i + pixels; i < end; i++)
                    data[i] = scale * (normalized[i] = (x[i] - m) * inv) + shift;
        });

        return MakeResult(data, Shape, [this, gamma, beta], result => () =>
        {
            var d = result.Grad!;
            if (gamma.NeedsGrad) gamma.EnsureGrad();
            if (NeedsGrad) EnsureGrad();
            AccumulateChannelSums(beta, d, n, channels, pixels);
            Parallel.For(0, channels, c =>
            {
                double sum = 0, along = 0;
                for (int img = 0; img < n; img++)
                {
                    int at = (img * channels + c) * pixels;
                    sum += SumOf(d.AsSpan(at, pixels));
                    along += TensorPrimitives.Dot<float>(d.AsSpan(at, pixels), normalized.AsSpan(at, pixels));
                }
                if (gamma.NeedsGrad) gamma.Grad![c] += (float)along;
                if (!NeedsGrad) return;
                // In training the mean and the variance depend on every input too; with fixed statistics they do not.
                float scale = gamma.Data[c] * invStd[c], mean = training ? (float)(sum / count) : 0f, slope = training ? (float)(along / count) : 0f;
                for (int img = 0; img < n; img++)
                    for (int i = (img * channels + c) * pixels, end = i + pixels; i < end; i++)
                        Grad![i] += scale * (d[i] - mean - slope * normalized[i]);
            });
        }, new BatchNormOp(channels, pixels, eps, momentum, training, runningMean, runningVariance));
    }

    /// <summary>Adds a learned [C, W] at every image and every row of [N, C·H·W] (PyTorch: a parameter [1, C, 1, W]).</summary>
    public Tensor AddChannelOffset(Tensor offset, int channels, int height, int width)
    {
        CheckRank2(this);
        if (Cols != channels * height * width || offset.Length != channels * width)
            throw new ArgumentException($"AddChannelOffset: {Cols} columns and an offset of {offset.Length} do not fit {channels} x {height} x {width}.");
        int rows = Rows * channels * height;

        if (WithoutNumbers(Shape, [this, offset], new ChannelOffsetOp(channels, height, width)) is { } recorded) return recorded;
        var data = new float[Length];
        for (int r = 0; r < rows; r++)
            TensorPrimitives.Add(Data.AsSpan(r * width, width), offset.Data.AsSpan(r / height % channels * width, width), data.AsSpan(r * width, width));

        return MakeResult(data, Shape, [this, offset], result => () =>
        {
            AccumulateGrad(this, result.Grad!);
            if (!offset.NeedsGrad) return;
            offset.EnsureGrad();
            for (int r = 0; r < rows; r++)
            {
                var into = offset.Grad!.AsSpan(r / height % channels * width, width);
                TensorPrimitives.Add(into, result.Grad!.AsSpan(r * width, width), into);
            }
        }, new ChannelOffsetOp(channels, height, width));
    }

    /// <summary>
    /// Binary cross-entropy on logits with a weight per element, in the form that cannot overflow:
    /// <c>w · (max(x, 0) − x·y + log(1 + exp(−|x|)))</c>, and of that the mean over the number of elements (as in PyTorch,
    /// not over the sum of the weights). Targets are 0 to 1; neither they nor the weights get a gradient.
    /// </summary>
    public Tensor BceWithLogits(Tensor targets, Tensor weights)
    {
        CheckSameShape(this, targets);
        CheckSameShape(this, weights);
        if (targets.NeedsGrad || weights.NeedsGrad) throw new ArgumentException("BceWithLogits gives no gradient to its targets and weights.");
        if (WithoutNumbers([1], [this, targets, weights], new BceWithLogitsOp()) is { } recorded) return recorded;
        float[] x = Data, y = targets.Data, w = weights.Data;
        double sum = 0;
        for (int i = 0; i < x.Length; i++)
            sum += w[i] * (Math.Max(x[i], 0f) - (double)x[i] * y[i] + Math.Log(1 + Math.Exp(-Math.Abs((double)x[i]))));

        return MakeResult([(float)(sum / x.Length)], [1], [this, targets, weights], result => () =>
        {
            EnsureGrad();
            float g = result.Grad![0] / x.Length;
            for (int i = 0; i < x.Length; i++)
            {
                float e = MathF.Exp(-MathF.Abs(x[i]));
                Grad![i] += g * w[i] * ((x[i] >= 0 ? 1f / (1f + e) : e / (1f + e)) - y[i]);
            }
        }, new BceWithLogitsOp());
    }

    private static void AccumulateChannelSums(Tensor perChannel, float[] grad, int n, int channels, int pixels)
    {
        if (!perChannel.NeedsGrad) return;
        perChannel.EnsureGrad();
        Parallel.For(0, channels, c =>
        {
            double sum = 0;
            for (int img = 0; img < n; img++) sum += SumOf(grad.AsSpan((img * channels + c) * pixels, pixels));
            perChannel.Grad![c] += (float)sum;
        });
    }

    private static double SumOf(ReadOnlySpan<float> values)
    {
        double sum = 0;
        foreach (float v in values) sum += v;
        return sum;
    }
}
