using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using D = ILGPU.Stride1D.Dense;

namespace MintPlayer.AI.ReinforcementLearning.Ilgpu;

internal static class Views
{
    /// <summary>The view without its first numbers.</summary>
    public static ArrayView1D<T, D> Behind<T>(this ArrayView1D<T, D> view, long at) where T : unmanaged => view.SubView(at, view.Length - at);
}

// The kernels of the operations that a network with bands needs (PLAN M78).
public sealed partial class IlgpuBackend
{
    /// <summary>
    /// Another order of up to four axes, in a form that a kernel can take: the sizes of the result, and for each of its axes how
    /// far apart its numbers lie in what it is made from.
    /// </summary>
    internal readonly struct AxisOrder
    {
        private readonly int _size1, _size2, _size3, _step0, _step1, _step2, _step3;

        /// <summary>Numbers of one example.</summary>
        public readonly int Size;

        private AxisOrder((int Size, int Step)[] axes)
        {
            Size = axes.Aggregate(1, (all, a) => all * a.Size);
            (int Size, int Step)[] four = [.. Enumerable.Repeat((1, 0), 4 - axes.Length), .. axes];
            (_size1, _size2, _size3) = (four[1].Size, four[2].Size, four[3].Size);
            (_step0, _step1, _step2, _step3) = (four[0].Step, four[1].Step, four[2].Step, four[3].Step);
        }

        public AxisOrder(IReadOnlyList<int> shape, IReadOnlyList<int> order) : this([.. order.Select(axis => (shape[axis], shape.Skip(axis + 1).Aggregate(1, (a, b) => a * b)))]) { }

        /// <summary>The order that gives the original back.</summary>
        public static AxisOrder Opposite(IReadOnlyList<int> shape, IReadOnlyList<int> order)
            => new([.. order.Select(axis => shape[axis])], [.. Enumerable.Range(0, order.Count).Select(axis => order.ToList().IndexOf(axis))]);

        public int Source(int place)
        {
            int example = place / Size, at = place % Size, c = at / _size3, b = c / _size2;
            return example * Size + b / _size1 * _step0 + b % _size1 * _step1 + c % _size2 * _step2 + at % _size3 * _step3;
        }
    }

    /// <summary>
    /// The product of some columns of a with the matrix b, into some columns of c: between two rows of a and of c lie numbers of
    /// other bands. A part is an image of <paramref name="rows"/> rows.
    /// </summary>
    internal readonly struct BandLayout(int rows, int cols, int red, int aStride, int bRow, int bCol, int cStride) : IProductLayout
    {
        private readonly int _red = red, _aStride = aStride, _bRow = bRow, _bCol = bCol, _cStride = cStride;
        public int Rows { get; } = rows;
        public int Cols { get; } = cols;
        public int Reduction(int part) => _red;
        public int A(int part, int row, int k) => (part * Rows + row) * _aStride + k;
        public int B(int part, int k, int col) => k * _bRow + col * _bCol;
        public float Start(ArrayView1D<float, D> bias, int row) => 0f;
        public int Target(int part, int row, int col) => (part * Rows + row) * _cStride + col;
    }

    internal void Permute<T>(ArrayView1D<T, D> from, ArrayView1D<T, D> to, AxisOrder axes) where T : unmanaged, INumber<T>
        => Kernel(("Permute", typeof(T)), acc => acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<T, D>, ArrayView1D<T, D>, AxisOrder>(Permute_Kernel<T>), "Permute")((int)to.Length, from, to, axes);

    private static void Permute_Kernel<T>(Index1D i, ArrayView1D<T, D> from, ArrayView1D<T, D> to, AxisOrder axes) where T : unmanaged, INumber<T>
        => to[i] = from[axes.Source(i)];

    /// <summary>
    /// Lines of numbers that are normalized together: the channels of a place, or the columns of a band. In every block of
    /// <paramref name="block"/> numbers <paramref name="lines"/> of them begin next to each other, and the numbers of one lie <paramref name="step"/> apart.
    /// </summary>
    internal readonly struct Lines(int size, int step, int lines, int block, int at)
    {
        private readonly int _step = step, _lines = lines, _block = block, _at = at;
        public readonly int Size = size;

        public int Count(long length) => (int)(length / _block * _lines);
        public int Place(int line, int k) => line / _lines * _block + line % _lines + _at + k * _step;

        /// <summary>Threads beside each other get numbers beside each other, which a card fetches at once.</summary>
        public Index2D Of(int thread, int count) => _step == 1 ? new Index2D(thread / Size, thread % Size) : new Index2D(thread % count, thread / count);
    }

    /// <summary>For each line the sum of x · y, in 32 bits.</summary>
    internal void SumLines<T>(ArrayView1D<T, D> x, ArrayView1D<T, D> y, ArrayView1D<float, D> sums, Lines lines) where T : unmanaged, INumber<T>
        => Kernel(("SumLines", typeof(T)), acc => acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<T, D>, ArrayView1D<T, D>, ArrayView1D<float, D>, Lines>(SumLines_Kernel<T>), "SumLines")((int)sums.Length, x, y, sums, lines);

    private static void SumLines_Kernel<T>(Index1D line, ArrayView1D<T, D> x, ArrayView1D<T, D> y, ArrayView1D<float, D> sums, Lines lines) where T : unmanaged, INumber<T>
    {
        float s = 0f;
        for (int k = 0; k < lines.Size; k++)
        {
            int at = lines.Place(line, k);
            s += x[at].Value * y[at].Value;
        }
        sums[line] = s;
    }

    /// <summary>y = x / max(‖x‖, eps) · √size for each line, from the sums of its squares.</summary>
    internal void NormalizeLines<T>(ArrayView1D<T, D> x, ArrayView1D<float, D> squares, ArrayView1D<T, D> y, Lines lines, float eps) where T : unmanaged, INumber<T>
        => Kernel(("NormalizeLines", typeof(T)), acc => acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<T, D>, ArrayView1D<float, D>, ArrayView1D<T, D>, Lines, float>(NormalizeLines_Kernel<T>), "NormalizeLines")((int)squares.Length * lines.Size, x, squares, y, lines, eps);

    private static void NormalizeLines_Kernel<T>(Index1D i, ArrayView1D<T, D> x, ArrayView1D<float, D> squares, ArrayView1D<T, D> y, Lines lines, float eps) where T : unmanaged, INumber<T>
    {
        var of = lines.Of(i, squares.IntLength);
        int at = lines.Place(of.X, of.Y);
        y[at] = default(T).Of(x[at].Value / XMath.Max(XMath.Sqrt(squares[of.X]), eps) * XMath.Sqrt((float)lines.Size));
    }

    /// <summary>The gradient of the input, in place of that of the normalized numbers; <paramref name="along"/> is the sum of their product. Zero for a line of zeros.</summary>
    internal void LinesBackward<T>(ArrayView1D<T, D> d, ArrayView1D<T, D> normalized, ArrayView1D<float, D> squares, ArrayView1D<float, D> along, Lines lines, float eps) where T : unmanaged, INumber<T>
        => Kernel(("LinesBackward", typeof(T)), acc => acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<T, D>, ArrayView1D<T, D>, ArrayView1D<float, D>, ArrayView1D<float, D>, Lines, float>(LinesBackward_Kernel<T>), "LinesBackward")((int)squares.Length * lines.Size, d, normalized, squares, along, lines, eps);

    private static void LinesBackward_Kernel<T>(Index1D i, ArrayView1D<T, D> d, ArrayView1D<T, D> normalized, ArrayView1D<float, D> squares, ArrayView1D<float, D> along, Lines lines, float eps) where T : unmanaged, INumber<T>
    {
        var of = lines.Of(i, squares.IntLength);
        int at = lines.Place(of.X, of.Y);
        float norm = XMath.Sqrt(squares[of.X]);
        d[at] = default(T).Of(norm < eps ? 0f : (d[at].Value - normalized[at].Value * (along[of.X] / lines.Size)) * (XMath.Sqrt((float)lines.Size) / norm));
    }

    /// <summary>y = x · gamma, where so many neighbours as <paramref name="inner"/> have the same gamma.</summary>
    internal void ScaleTo<T>(ArrayView1D<T, D> x, ArrayView1D<float, D> gamma, ArrayView1D<T, D> y, int inner) where T : unmanaged, INumber<T>
        => Kernel(("ScaleTo", typeof(T)), acc => acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<T, D>, ArrayView1D<float, D>, ArrayView1D<T, D>, int>(ScaleTo_Kernel<T>), "ScaleTo")((int)x.Length, x, gamma, y, inner);

    private static void ScaleTo_Kernel<T>(Index1D i, ArrayView1D<T, D> x, ArrayView1D<float, D> gamma, ArrayView1D<T, D> y, int inner) where T : unmanaged, INumber<T>
        => y[i] = default(T).Of(x[i].Value * gamma[i / inner % gamma.IntLength]);

    /// <summary>As <see cref="SumColumns"/>, of the products of two arrays.</summary>
    internal void SumColumnProducts<T>(ArrayView1D<T, D> x, ArrayView1D<T, D> y, ArrayView1D<float, D> parts, int width, int rowsPerPart) where T : unmanaged, INumber<T>
        => Kernel(("SumColumnProducts", typeof(T)), acc => acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<T, D>, ArrayView1D<T, D>, ArrayView1D<float, D>, int, int>(SumColumnProducts_Kernel<T>), "SumColumnProducts")((int)parts.Length, x, y, parts, width, rowsPerPart);

    private static void SumColumnProducts_Kernel<T>(Index1D i, ArrayView1D<T, D> x, ArrayView1D<T, D> y, ArrayView1D<float, D> parts, int width, int rowsPerPart) where T : unmanaged, INumber<T>
    {
        float s = 0f;
        int from = i / width * rowsPerPart * width + i % width, to = XMath.Min(from + rowsPerPart * width, x.IntLength);
        for (int at = from; at < to; at += width) s += x[at].Value * y[at].Value;
        parts[i] = s;
    }

    /// <summary>Φ(x) with the formula of <see cref="Core.Numerics.ManagedBackend"/>, in 32 bits.</summary>
    private static float NormalBelow(float x)
    {
        float z = XMath.Abs(x) * 0.70710678f, t = 1f / (1f + 0.3275911f * z);
        float above = 0.5f * t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f)))) * XMath.Exp(-z * z);
        return x < 0f ? above : 1f - above;
    }

    internal void GeluTo<T>(ArrayView1D<T, D> x, ArrayView1D<T, D> y) where T : unmanaged, INumber<T>
        => Kernel(("GeluTo", typeof(T)), acc => acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<T, D>, ArrayView1D<T, D>>(GeluTo_Kernel<T>), "GeluTo")((int)x.Length, x, y);

    private static void GeluTo_Kernel<T>(Index1D i, ArrayView1D<T, D> x, ArrayView1D<T, D> y) where T : unmanaged, INumber<T>
        => y[i] = default(T).Of(x[i].Value * NormalBelow(x[i].Value));

    /// <summary>In place, from what went in and not from the result, as the other activations do.</summary>
    internal void GeluBackward<T>(ArrayView1D<T, D> d, ArrayView1D<T, D> x) where T : unmanaged, INumber<T>
        => Kernel(("GeluBackward", typeof(T)), acc => acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<T, D>, ArrayView1D<T, D>>(GeluBackward_Kernel<T>), "GeluBackward")((int)d.Length, d, x);

    private static void GeluBackward_Kernel<T>(Index1D i, ArrayView1D<T, D> d, ArrayView1D<T, D> x) where T : unmanaged, INumber<T>
        => d[i] = default(T).Of(d[i].Value * (NormalBelow(x[i].Value) + x[i].Value * XMath.Exp(-0.5f * x[i].Value * x[i].Value) * 0.39894228f));

    /// <summary>Adds <paramref name="size"/> numbers for every example to a block <paramref name="at"/> numbers further in something larger.</summary>
    internal void AddBlocks<T>(ArrayView1D<T, D> from, int size, ArrayView1D<T, D> to, int toStride, int at, int examples) where T : unmanaged, INumber<T>
        => Kernel(("AddBlocks", typeof(T)), acc => acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<T, D>, ArrayView1D<T, D>, int, Index2D>(AddBlocks_Kernel<T>), "AddBlocks")(size * examples, from, to, size, new Index2D(toStride, at));

    private static void AddBlocks_Kernel<T>(Index1D i, ArrayView1D<T, D> from, ArrayView1D<T, D> to, int size, Index2D target) where T : unmanaged, INumber<T>
    {
        int place = i / size * target.X + target.Y + i % size;
        to[place] = default(T).Of(to[place].Value + from[i].Value);
    }
}
