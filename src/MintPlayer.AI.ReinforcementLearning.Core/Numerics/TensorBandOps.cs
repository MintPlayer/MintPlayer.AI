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
        var data = new float[n * size];
        for (int i = 0; i < n; i++) Data.AsSpan(i * stride + at, size).CopyTo(data.AsSpan(i * size));

        return MakeResult(data, [n, size], [this], result => () =>
        {
            EnsureGrad();
            for (int i = 0; i < n; i++)
                for (int k = 0; k < size; k++) Grad![i * stride + at + k] += result.Grad![i * size + k];
        }, new SliceOp(from, count, channels, height, width));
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
