namespace MintPlayer.AI.ReinforcementLearning.Core.Numerics;

// What a network needs that divides a sound into bands (PLAN M78, issues #87 to #92). Images are [N, C·H·W].
public sealed partial class Tensor
{
    /// <summary>
    /// Changes the order of the axes of every example (PyTorch's <c>permute</c>, with the batch left in front):
    /// axis k of the result is axis <c>order[k]</c> of <paramref name="shape"/>. [N, size] → [N, size].
    /// </summary>
    /// <param name="shape">The sizes of one example, two to four of them.</param>
    public Tensor Permute(int[] shape, int[] order)
    {
        CheckRank2(this);
        if (shape.Length is < 2 or > 4 || shape.Any(s => s < 1) || shape.Aggregate(1L, (a, b) => a * b) != Cols)
            throw new ArgumentException($"Permute: {Cols} columns are not two to four axes of {string.Join('x', shape)}.");
        if (!order.Order().SequenceEqual(Enumerable.Range(0, shape.Length)))
            throw new ArgumentException($"Permute: ({string.Join(", ", order)}) does not name each of the {shape.Length} axes once.");

        int n = Rows, size = Cols;
        if (WithoutNumbers([n, size], [this], new PermuteOp([.. shape], [.. order])) is { } recorded) return recorded;
        int[] from = SourcesOf(shape, order);
        var data = new float[Length];
        Parallel.For(0, n, i =>
        {
            for (int k = 0; k < size; k++) data[i * size + k] = Data[i * size + from[k]];
        });

        return MakeResult(data, [n, size], [this], result => () =>
        {
            EnsureGrad();
            Parallel.For(0, n, i =>
            {
                for (int k = 0; k < size; k++) Grad![i * size + from[k]] += result.Grad![i * size + k];
            });
        }, new PermuteOp([.. shape], [.. order]));
    }

    /// <summary>
    /// Takes <paramref name="count"/> channels of an image, beginning with <paramref name="from"/>: [N, C·H·W] → [N, count·H·W]. The
    /// opposite of <see cref="ConcatChannels"/>. A gated layer makes twice the channels and uses one half to open and close the other.
    /// </summary>
    public Tensor SliceChannels(int from, int count, int channels, int height, int width)
    {
        CheckRank2(this);
        if (channels < 1 || height < 1 || width < 1 || Cols != channels * height * width) throw new ArgumentException($"SliceChannels: {Cols} columns are not {channels} channels of {height} x {width}.");
        if (from < 0 || count < 1 || from > channels - count) throw new ArgumentException($"SliceChannels: there are no {count} channels from {from} in {channels}.");

        int n = Rows, stride = Cols, size = count * height * width, at = from * height * width;
        if (WithoutNumbers([n, size], [this], new SliceOp(from, count, channels, height, width)) is { } recorded) return recorded;
        var data = new float[n * size];
        for (int i = 0; i < n; i++) Data.AsSpan(i * stride + at, size).CopyTo(data.AsSpan(i * size));

        return MakeResult(data, [n, size], [this], result => () =>
        {
            EnsureGrad();
            for (int i = 0; i < n; i++)
                for (int k = 0; k < size; k++) Grad![i * stride + at + k] += result.Grad![i * size + k];
        }, new SliceOp(from, count, channels, height, width));
    }

    /// <summary>
    /// A fully connected layer for each band of an image: band i connects <c>inSizes[i]</c> columns with <c>outSizes[i]</c> columns
    /// and nothing else, with the same weights for every channel and row. [N, C·H·Σin] → [N, C·H·Σout]. The weight is one tensor of
    /// Σ in·out numbers: for each band its [in, out] as in <see cref="WidthLinear"/>, one behind the other. Bias [Σout].
    /// </summary>
    public Tensor BandLinear(Tensor weight, Tensor bias, int[] inSizes, int[] outSizes, int channels, int height)
    {
        CheckRank2(this);
        if (inSizes.Length == 0 || inSizes.Length != outSizes.Length || inSizes.Concat(outSizes).Any(s => s < 1)) throw new ArgumentException($"BandLinear needs a positive size on both sides of every band, got {inSizes.Length} and {outSizes.Length} sizes.");
        var op = new BandLinearOp([.. inSizes], [.. outSizes], channels, height);
        int width = op.Width, outWidth = op.OutWidth, rows = Rows * channels * height;
        if (channels < 1 || height < 1 || Cols != channels * height * width) throw new ArgumentException($"BandLinear: {Cols} columns are not {channels} x {height} rows of {width}.");
        int weights = op.Bands().Sum(b => b.In * b.Out);
        if (weight.Length != weights || bias.Length != outWidth) throw new ArgumentException($"BandLinear needs {weights} weights and a bias of {outWidth}, got {weight.Length} and {bias.Length}.");

        if (WithoutNumbers([Rows, channels * height * outWidth], [this, weight, bias], op) is { } recorded) return recorded;
        var data = new float[checked(rows * outWidth)];
        foreach (var b in op.Bands())
        {
            var y = new float[rows * b.Out];
            for (int r = 0; r < rows; r++) bias.Data.AsSpan(b.OutAt, b.Out).CopyTo(y.AsSpan(r * b.Out));
            Backend.Current.Gemm(Columns(Data, width, b.InAt, b.In), weight.Data.AsSpan(b.WeightAt, b.In * b.Out), y, rows, b.In, b.Out);
            for (int r = 0; r < rows; r++) y.AsSpan(r * b.Out, b.Out).CopyTo(data.AsSpan(r * outWidth + b.OutAt));
        }

        return MakeResult(data, [Rows, channels * height * outWidth], [this, weight, bias], result => () =>
        {
            if (weight.NeedsGrad) weight.EnsureGrad();
            if (NeedsGrad) EnsureGrad();
            foreach (var b in op.Bands())
            {
                float[] d = Columns(result.Grad!, outWidth, b.OutAt, b.Out);
                if (weight.NeedsGrad) Backend.Current.GemmTransposeA(Columns(Data, width, b.InAt, b.In), d, weight.Grad.AsSpan(b.WeightAt, b.In * b.Out), rows, b.In, b.Out);
                if (!NeedsGrad) continue;
                var dx = new float[rows * b.In];
                Backend.Current.GemmTransposeB(d, weight.Data.AsSpan(b.WeightAt, b.In * b.Out), dx, rows, b.In, b.Out);
                for (int r = 0; r < rows; r++)
                    for (int c = 0; c < b.In; c++) Grad![r * width + b.InAt + c] += dx[r * b.In + c];
            }
            if (!bias.NeedsGrad) return;
            bias.EnsureGrad();
            var sums = new double[outWidth];
            for (int i = 0; i < result.Grad!.Length; i++) sums[i % outWidth] += result.Grad[i];
            for (int i = 0; i < outWidth; i++) bias.Grad![i] += (float)sums[i];
        }, op);

        float[] Columns(float[] from, int stride, int at, int count)
        {
            var some = new float[rows * count];
            for (int r = 0; r < rows; r++) from.AsSpan(r * stride + at, count).CopyTo(some.AsSpan(r * count));
            return some;
        }
    }

    /// <summary>For each place in an example of the result: the place that its number comes from.</summary>
    private static int[] SourcesOf(int[] shape, int[] order)
    {
        var strides = new int[shape.Length];
        for (int axis = shape.Length - 1, stride = 1; axis >= 0; stride *= shape[axis--]) strides[axis] = stride;
        int[] from = [0];
        foreach (int axis in order)
        {
            var longer = new int[from.Length * shape[axis]];
            for (int i = 0; i < longer.Length; i++) longer[i] = from[i / shape[axis]] + i % shape[axis] * strides[axis];
            from = longer;
        }
        return from;
    }
}
