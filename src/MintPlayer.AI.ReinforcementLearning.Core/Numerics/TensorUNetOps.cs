namespace MintPlayer.AI.ReinforcementLearning.Core.Numerics;

// What a U-Net needs besides the operations of TensorImageOps.cs (PLAN M77, issues #75 to #80). Images are [N, C·H·W].
public sealed partial class Tensor
{
    /// <summary>
    /// Puts the channels of <paramref name="other"/> behind those of this image: [N, A·H·W] and [N, B·H·W] → [N, (A+B)·H·W].
    /// The two may be the same tensor.
    /// </summary>
    public Tensor ConcatChannels(Tensor other, int channelsA, int channelsB, int height, int width)
    {
        CheckRank2(this);
        CheckRank2(other);
        int sizeA = channelsA * height * width, sizeB = channelsB * height * width, n = Rows;
        if (channelsA < 1 || channelsB < 1 || Cols != sizeA || other.Cols != sizeB || other.Rows != n)
            throw new ArgumentException($"ConcatChannels: [{Rows},{Cols}] and [{other.Rows},{other.Cols}] are not {channelsA} and {channelsB} channels of {height} x {width}.");

        if (WithoutNumbers([n, sizeA + sizeB], [this, other], new ConcatOp(channelsA, channelsB, height, width)) is { } recorded) return recorded;
        var data = new float[checked(n * (sizeA + sizeB))];
        for (int i = 0; i < n; i++)
        {
            Data.AsSpan(i * sizeA, sizeA).CopyTo(data.AsSpan(i * (sizeA + sizeB)));
            other.Data.AsSpan(i * sizeB, sizeB).CopyTo(data.AsSpan(i * (sizeA + sizeB) + sizeA));
        }

        return MakeResult(data, [n, sizeA + sizeB], [this, other], result => () =>
        {
            Take(this, sizeA, 0);
            Take(other, sizeB, sizeA);

            void Take(Tensor into, int size, int at)
            {
                if (!into.NeedsGrad) return;
                into.EnsureGrad();
                for (int i = 0; i < n; i++)
                    for (int k = 0; k < size; k++) into.Grad![i * size + k] += result.Grad![i * (sizeA + sizeB) + at + k];
            }
        }, new ConcatOp(channelsA, channelsB, height, width));
    }

    /// <summary>
    /// A transposed convolution (PyTorch's <c>ConvTranspose2d</c>), which enlarges an image where a <see cref="Conv2D(Tensor, Tensor, Conv2DShape)"/>
    /// with a stride makes it smaller: [N, inC·inH·inW] → [N, outC·outH·outW]. It is the input gradient of that convolution
    /// (<see cref="ConvTranspose2DShape.Mirror"/>), and shares its layout: weight [outC·kH·kW, inC], bias [outC].
    /// </summary>
    public Tensor ConvTranspose2D(Tensor weight, Tensor bias, ConvTranspose2DShape shape)
    {
        CheckRank2(this);
        shape.Validate();
        var g = shape.Mirror;
        int n = Rows, inC = shape.InC, outC = shape.OutC, taps = outC * g.KH * g.KW, inPixels = shape.InH * shape.InW, outPixels = g.InH * g.InW, m = checked(n * inPixels);
        if (Cols != inC * inPixels) throw new ArgumentException($"ConvTranspose2D input cols {Cols} != inC·inH·inW = {inC * inPixels}.");
        if (weight.Rows != taps || weight.Cols != inC) throw new ArgumentException($"ConvTranspose2D weight must be [{taps},{inC}], got [{weight.Rows},{weight.Cols}].");
        if (bias.Length != outC) throw new ArgumentException($"ConvTranspose2D bias length {bias.Length} != outC {outC}.");

        if (WithoutNumbers([n, outC * outPixels], [this, weight, bias], new ConvTransposeOp(shape)) is { } recorded) return recorded;
        var pixels = new float[m * inC];
        GatherNCHWToMOutC(Data, pixels, n, inC, shape.InH, shape.InW);
        var spread = new float[checked(m * taps)];
        Backend.Current.GemmTransposeB(pixels, weight.Data, spread, m, taps, inC);
        var data = new float[checked(n * outC * outPixels)];
        for (int i = 0; i < n * outC; i++) Array.Fill(data, bias.Data[i % outC], i * outPixels, outPixels);
        Col2Im(spread, data, n, g);

        return MakeResult(data, [n, outC * outPixels], [this, weight, bias], result => () =>
        {
            AccumulateChannelSums(bias, result.Grad!, n, outC, outPixels);
            if (!weight.NeedsGrad && !NeedsGrad) return;
            var seen = new float[m * taps];
            Im2Col(result.Grad!, seen, n, g);
            if (weight.NeedsGrad)
            {
                weight.EnsureGrad();
                Backend.Current.GemmTransposeA(seen, pixels, weight.Grad!, m, taps, inC);
            }
            if (NeedsGrad)
            {
                var back = new float[m * inC];
                Backend.Current.Gemm(seen, weight.Data, back, m, taps, inC);
                var image = new float[Length];
                ScatterMOutCToNCHW(back, new float[inC], image, n, inC, shape.InH, shape.InW);
                AccumulateGrad(this, image);
            }
        }, new ConvTransposeOp(shape));
    }

    /// <summary>
    /// A fully connected layer along the width of an image, with the same weights for every channel and row:
    /// [N, C·H·W] → [N, C·H·W2], weight [W, W2], bias [W2]. In a picture of sound it connects all frequencies of one moment.
    /// </summary>
    public Tensor WidthLinear(Tensor weight, Tensor bias, int channels, int height)
    {
        CheckRank2(this);
        CheckRank2(weight);
        int width = weight.Rows, outWidth = weight.Cols, rows = Rows * channels * height;
        if (channels < 1 || height < 1 || Cols != channels * height * width) throw new ArgumentException($"WidthLinear: {Cols} columns are not {channels} x {height} rows of {width}.");
        if (bias.Length != outWidth) throw new ArgumentException($"WidthLinear bias length {bias.Length} != {outWidth}.");

        if (WithoutNumbers([Rows, channels * height * outWidth], [this, weight, bias], new WidthLinearOp(channels, height, width, outWidth)) is { } recorded) return recorded;
        var data = new float[checked(rows * outWidth)];
        for (int r = 0; r < rows; r++) bias.Data.CopyTo(data, r * outWidth);
        Backend.Current.Gemm(Data, weight.Data, data, rows, width, outWidth);

        return MakeResult(data, [Rows, channels * height * outWidth], [this, weight, bias], result => () =>
        {
            var d = result.Grad!;
            if (weight.NeedsGrad)
            {
                weight.EnsureGrad();
                Backend.Current.GemmTransposeA(Data, d, weight.Grad!, rows, width, outWidth);
            }
            if (bias.NeedsGrad)
            {
                bias.EnsureGrad();
                var sums = new double[outWidth];
                for (int i = 0; i < d.Length; i++) sums[i % outWidth] += d[i];
                for (int i = 0; i < outWidth; i++) bias.Grad![i] += (float)sums[i];
            }
            if (NeedsGrad)
            {
                EnsureGrad();
                Backend.Current.GemmTransposeB(d, weight.Data, Grad!, rows, width, outWidth);
            }
        }, new WidthLinearOp(channels, height, width, outWidth));
    }

    /// <summary>
    /// Group normalization over [N, C·P], as PyTorch's <c>GroupNorm</c>: the mean and the (biased) variance of each example
    /// and each group of neighbouring channels, then a scale and a shift per channel. An example does not depend on the others
    /// in its batch, and there is no difference between training and use.
    /// </summary>
    public Tensor GroupNorm(Tensor gamma, Tensor beta, int groups, float eps = 1e-5f)
    {
        CheckRank2(this);
        int channels = gamma.Length;
        if (groups < 1 || channels % groups != 0) throw new ArgumentException($"GroupNorm: {channels} channels do not divide into {groups} groups.");
        if (beta.Length != channels || Cols % channels != 0) throw new ArgumentException($"GroupNorm: {Cols} columns, gamma {channels} and beta {beta.Length} do not belong together.");
        int n = Rows, pixels = Cols / channels, perGroup = channels / groups, size = perGroup * pixels;
        if (WithoutNumbers(Shape, [this, gamma, beta], new GroupNormOp(groups, channels, pixels, eps)) is { } recorded) return recorded;
        var x = Data;

        var data = new float[Length];
        var normalized = new float[Length];
        var invStd = new float[n * groups];
        Parallel.For(0, n * groups, g =>
        {
            var group = x.AsSpan(g * size, size);
            double mean = SumOf(group) / size, squares = 0;
            foreach (float v in group) squares += (v - mean) * (v - mean);
            float inv = invStd[g] = (float)(1 / Math.Sqrt(squares / size + eps)), m = (float)mean;
            for (int i = g * size, end = i + size; i < end; i++)
            {
                int c = i / pixels % channels;
                data[i] = gamma.Data[c] * (normalized[i] = (x[i] - m) * inv) + beta.Data[c];
            }
        });

        return MakeResult(data, Shape, [this, gamma, beta], result => () =>
        {
            var d = result.Grad!;
            AccumulateChannelSums(beta, d, n, channels, pixels);
            if (gamma.NeedsGrad)
            {
                gamma.EnsureGrad();
                Parallel.For(0, channels, c =>
                {
                    double along = 0;
                    for (int i = 0; i < n; i++)
                        for (int k = (i * channels + c) * pixels, end = k + pixels; k < end; k++) along += (double)d[k] * normalized[k];
                    gamma.Grad![c] += (float)along;
                });
            }
            if (!NeedsGrad) return;
            EnsureGrad();
            Parallel.For(0, n * groups, g =>
            {
                double sum = 0, along = 0;
                for (int i = g * size, end = i + size; i < end; i++)
                {
                    double scaled = (double)d[i] * gamma.Data[i / pixels % channels];
                    sum += scaled;
                    along += scaled * normalized[i];
                }
                float mean = (float)(sum / size), slope = (float)(along / size);
                for (int i = g * size, end = i + size; i < end; i++)
                    Grad![i] += invStd[g] * (d[i] * gamma.Data[i / pixels % channels] - mean - slope * normalized[i]);
            });
        }, new GroupNormOp(groups, channels, pixels, eps));
    }

    /// <summary>
    /// The mean over all elements of <c>weight · |this − target|</c> (over their number, as <see cref="BceWithLogits"/>, not over
    /// the sum of the weights). Where the difference is exactly 0, so is the gradient. Neither targets nor weights get one.
    /// </summary>
    public Tensor L1Loss(Tensor targets, Tensor weights) => ElementLoss(targets, weights, new L1LossOp(), Math.Abs, d => Math.Sign(d));

    /// <summary>The mean over all elements of <c>weight · (this − target)²</c>, as <see cref="L1Loss"/>.</summary>
    public Tensor SquaredLoss(Tensor targets, Tensor weights) => ElementLoss(targets, weights, new SquaredLossOp(), d => d * d, d => 2 * d);

    private Tensor ElementLoss(Tensor targets, Tensor weights, LossOp op, Func<double, double> loss, Func<double, double> slope)
    {
        CheckSameShape(this, targets);
        CheckSameShape(this, weights);
        if (targets.NeedsGrad || weights.NeedsGrad) throw new ArgumentException("A loss gives no gradient to its targets and weights.");
        if (WithoutNumbers([1], [this, targets, weights], op) is { } recorded) return recorded;
        float[] x = Data, y = targets.Data, w = weights.Data;
        double sum = 0;
        for (int i = 0; i < x.Length; i++) sum += w[i] * loss((double)x[i] - y[i]);

        return MakeResult([(float)(sum / x.Length)], [1], [this, targets, weights], result => () =>
        {
            EnsureGrad();
            double g = result.Grad![0] / (double)x.Length;
            for (int i = 0; i < x.Length; i++) Grad![i] += (float)(g * w[i] * slope((double)x[i] - y[i]));
        }, op);
    }

    /// <summary>Several losses as one, each times its factor, to train with all of them at once.</summary>
    public static Tensor SumLosses(params (Tensor Loss, float Factor)[] losses)
    {
        if (losses.Length == 0 || losses.Any(l => l.Loss.Length != 1)) throw new ArgumentException("SumLosses takes one or more losses, each a single number.");
        if (WithoutNumbers([1], [.. losses.Select(l => l.Loss)], new LossSumOp([.. losses.Select(l => l.Factor)])) is { } recorded) return recorded;
        float total = 0;
        foreach (var (loss, factor) in losses) total += factor * loss.Data[0];
        return MakeResult([total], [1], [.. losses.Select(l => l.Loss)], result => () =>
        {
            foreach (var (loss, factor) in losses)
            {
                if (!loss.NeedsGrad) continue;
                loss.EnsureGrad();
                loss.Grad![0] += factor * result.Grad![0];
            }
        }, new LossSumOp([.. losses.Select(l => l.Factor)]));
    }
}
