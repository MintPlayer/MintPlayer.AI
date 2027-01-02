using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using D = ILGPU.Stride1D.Dense;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace MintPlayer.AI.ReinforcementLearning.Ilgpu;

// The kernels of attention (PLAN M78.9). It is done in pieces: some rows of one head of one example. What a piece needs is lifted out
// of the images into 32 bits, whatever these have, so that no score can become too large and no table has to be kept.
public sealed partial class IlgpuBackend
{
    /// <summary>
    /// Some rows of one head of one example. In a piece its numbers are [row, number of the head, place]; in the image the rows of a
    /// channel lie together.
    /// </summary>
    internal readonly struct HeadRows(int at, int rows, int size, int height, int width)
    {
        private readonly int _at = at, _pixels = height * width;
        /// <summary>How many rows, numbers in the head, and places in a row.</summary>
        public readonly int Rows = rows, Size = size, Width = width;

        public int Length => Rows * Size * Width;
        public int InImage(int row, int number, int place) => _at + number * _pixels + row * Width + place;
        public int InPiece(int row, int number, int place) => (row * Size + number) * Width + place;
    }

    /// <summary>Takes a piece out of an image. With <paramref name="turns"/>, each pair of numbers is turned by its place.</summary>
    internal void Lift<T>(ArrayView1D<T, D> image, V piece, V? turns, HeadRows rows) where T : unmanaged, INumber<T>
        => Kernel(("Lift", typeof(T)), acc => acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<T, D>, V, V, int, HeadRows>(Lift_Kernel<T>), "Lift")(rows.Length, image, piece, turns ?? piece, turns is null ? 0 : 1, rows);

    private static void Lift_Kernel<T>(Index1D i, ArrayView1D<T, D> image, V piece, V turns, int turned, HeadRows rows) where T : unmanaged, INumber<T>
    {
        int place = i % rows.Width, line = i / rows.Width, number = line % rows.Size, row = line / rows.Size;
        float value = image[rows.InImage(row, number, place)].Value;
        if (turned != 0)
        {
            int at = (number / 2 * rows.Width + place) * 2;
            float other = image[rows.InImage(row, number ^ 1, place)].Value * turns[at + 1];
            value = value * turns[at] + (number % 2 == 0 ? -other : other);
        }
        piece[i] = value;
    }

    /// <summary>Puts a piece in its place in an image. With <paramref name="turns"/>, each pair of numbers is turned back first.</summary>
    internal void Lower<T>(V piece, ArrayView1D<T, D> image, V? turns, HeadRows rows) where T : unmanaged, INumber<T>
        => Kernel(("Lower", typeof(T)), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, ArrayView1D<T, D>, V, int, HeadRows>(Lower_Kernel<T>), "Lower")(rows.Length, piece, image, turns ?? piece, turns is null ? 0 : 1, rows);

    private static void Lower_Kernel<T>(Index1D i, V piece, ArrayView1D<T, D> image, V turns, int turned, HeadRows rows) where T : unmanaged, INumber<T>
    {
        int place = i % rows.Width, line = i / rows.Width, number = line % rows.Size, row = line / rows.Size;
        float value = piece[i];
        if (turned != 0)
        {
            int at = (number / 2 * rows.Width + place) * 2;
            float other = piece[rows.InPiece(row, number ^ 1, place)] * turns[at + 1];
            value = value * turns[at] + (number % 2 == 0 ? other : -other);
        }
        image[rows.InImage(row, number, place)] = default(T).Of(value);
    }

    private const int LineThreads = 64;

    // A group of threads for each line of each table, which read neighbouring numbers together.
    private KernelConfig Groups(int rows, int width, out int threads)
    {
        threads = Math.Min(Math.Min(LineThreads, width), _accelerator.MaxNumThreadsPerGroup);
        return new KernelConfig(new Index3D(width, rows, 1), new Index3D(threads, 1, 1));
    }

    /// <summary>
    /// Scores become parts of one, for each line of <paramref name="width"/> numbers in <paramref name="rows"/> tables: the softmax of
    /// score · scale. The largest score of a line is taken off first, so nothing can become too large.
    /// </summary>
    internal void Softmax(V tables, int rows, int width, float scale)
    {
        var kernel = Kernel(nameof(Softmax), acc => acc.LoadStreamKernel<V, int, int, float>(Softmax_Kernel));
        kernel(Groups(rows, width, out int threads), tables, width, threads, scale);
    }

    private static void Softmax_Kernel(V tables, int width, int threads, float scale)
    {
        var shared = SharedMemory.Allocate<float>(LineThreads);
        int id = Group.IdxX, from = (Grid.IdxY * width + Grid.IdxX) * width;
        float most = float.MinValue;
        for (int k = id; k < width; k += threads) most = XMath.Max(most, tables[from + k]);
        shared[id] = most;
        Group.Barrier();
        for (int t = 0; t < threads; t++) most = XMath.Max(most, shared[t]);
        Group.Barrier();

        float part = 0f, sum = 0f;
        for (int k = id; k < width; k += threads)
        {
            float e = XMath.Exp((tables[from + k] - most) * scale);
            tables[from + k] = e;
            part += e;
        }
        shared[id] = part;
        Group.Barrier();
        for (int t = 0; t < threads; t++) sum += shared[t];
        for (int k = id; k < width; k += threads) tables[from + k] /= sum;
    }

    /// <summary>The gradient of the scores, in place of that of the parts (<paramref name="slopes"/>): <c>p · (g − Σ p · g) · scale</c> for each line.</summary>
    internal void SoftmaxBackward(V tables, V slopes, int rows, int width, float scale)
    {
        var kernel = Kernel(nameof(SoftmaxBackward), acc => acc.LoadStreamKernel<V, V, int, int, float>(SoftmaxBackward_Kernel));
        kernel(Groups(rows, width, out int threads), tables, slopes, width, threads, scale);
    }

    private static void SoftmaxBackward_Kernel(V tables, V slopes, int width, int threads, float scale)
    {
        var shared = SharedMemory.Allocate<float>(LineThreads);
        int id = Group.IdxX, from = (Grid.IdxY * width + Grid.IdxX) * width;
        float part = 0f, along = 0f;
        for (int k = id; k < width; k += threads) part += tables[from + k] * slopes[from + k];
        shared[id] = part;
        Group.Barrier();
        for (int t = 0; t < threads; t++) along += shared[t];
        for (int k = id; k < width; k += threads) slopes[from + k] = tables[from + k] * (slopes[from + k] - along) * scale;
    }

    /// <summary>y = x · gate, where one number of the gate counts for the <paramref name="size"/> channels of its head.</summary>
    internal void GateTo<T>(ArrayView1D<T, D> x, ArrayView1D<T, D> gate, ArrayView1D<T, D> y, int size, int pixels) where T : unmanaged, INumber<T>
        => Kernel(("GateTo", typeof(T)), acc => acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<T, D>, ArrayView1D<T, D>, ArrayView1D<T, D>, int, int>(GateTo_Kernel<T>), "GateTo")((int)y.Length, x, gate, y, size, pixels);

    private static void GateTo_Kernel<T>(Index1D i, ArrayView1D<T, D> x, ArrayView1D<T, D> gate, ArrayView1D<T, D> y, int size, int pixels) where T : unmanaged, INumber<T>
        => y[i] = default(T).Of(x[i].Value * gate[i / pixels / size * pixels + i % pixels].Value);

    /// <summary>The gradient of a gate: for each of its numbers the sum of x · dy over the channels of its head.</summary>
    internal void GateBackward<T>(ArrayView1D<T, D> x, ArrayView1D<T, D> dy, ArrayView1D<T, D> dGate, int size, int pixels) where T : unmanaged, INumber<T>
        => Kernel(("GateBackward", typeof(T)), acc => acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<T, D>, ArrayView1D<T, D>, ArrayView1D<T, D>, int, int>(GateBackward_Kernel<T>), "GateBackward")((int)dGate.Length, x, dy, dGate, size, pixels);

    private static void GateBackward_Kernel<T>(Index1D i, ArrayView1D<T, D> x, ArrayView1D<T, D> dy, ArrayView1D<T, D> dGate, int size, int pixels) where T : unmanaged, INumber<T>
    {
        int from = i / pixels * size * pixels + i % pixels;
        float s = 0f;
        for (int c = 0; c < size; c++) s += x[from + c * pixels].Value * dy[from + c * pixels].Value;
        dGate[i] = default(T).Of(s);
    }
}
