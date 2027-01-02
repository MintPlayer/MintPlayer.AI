using ILGPU;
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

    /// <summary>Adds <paramref name="size"/> numbers for every example to a block <paramref name="at"/> numbers further in something larger.</summary>
    internal void AddBlocks<T>(ArrayView1D<T, D> from, int size, ArrayView1D<T, D> to, int toStride, int at, int examples) where T : unmanaged, INumber<T>
        => Kernel(("AddBlocks", typeof(T)), acc => acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<T, D>, ArrayView1D<T, D>, int, Index2D>(AddBlocks_Kernel<T>), "AddBlocks")(size * examples, from, to, size, new Index2D(toStride, at));

    private static void AddBlocks_Kernel<T>(Index1D i, ArrayView1D<T, D> from, ArrayView1D<T, D> to, int size, Index2D target) where T : unmanaged, INumber<T>
    {
        int place = i / size * target.X + target.Y + i % size;
        to[place] = default(T).Of(to[place].Value + from[i].Value);
    }
}
