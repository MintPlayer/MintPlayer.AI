using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace MintPlayer.AI.ReinforcementLearning.Ilgpu;

// The kernels of DeviceGraphTrainer (PLAN M76.4). They are compiled when first used, so that whoever never trains such a
// network does not wait for them. They and the types they use stay inside IlgpuBackend because coverage
// measurement skips this class by its name: instrumented kernels do not compile.
public sealed partial class IlgpuBackend
{
    /// <summary>
    /// Where the numbers of one matrix product are. The kernel asks for each element of a and b, so an image can be read as
    /// the matrix that a convolution makes of it, without writing that matrix (im2col) to memory first.
    /// A product has parts, which are calculated side by side.
    /// </summary>
    internal interface IProductLayout
    {
        int Rows { get; }
        int Cols { get; }
        int Reduction(int part);
        float A(V a, int part, int row, int k);
        float B(V b, int part, int k, int col);
        /// <summary>Added to a row (the bias of a convolution).</summary>
        float Start(V bias, int row);
        /// <summary>Where the outcome goes, or below 0 for nowhere.</summary>
        int Target(int part, int row, int col);
    }

    /// <summary>Plain numbers in rows and columns; all that a 1x1 convolution needs. With pieces, a part is one piece of the sum of one image.</summary>
    internal readonly struct StridedLayout(int rows, int cols, int red, int aRow, int aCol, int aImage, int bRow, int bCol, int bImage, int partSize, bool bias, int pieces = 1, int chunk = 0) : IProductLayout
    {
        private readonly int _red = red, _aRow = aRow, _aCol = aCol, _aImage = aImage, _bRow = bRow, _bCol = bCol, _bImage = bImage, _partSize = partSize, _bias = bias ? 1 : 0, _pieces = pieces, _chunk = chunk;
        public int Rows { get; } = rows;
        public int Cols { get; } = cols;
        public int Reduction(int part) => _pieces == 1 ? _red : XMath.Min(_chunk, _red - part % _pieces * _chunk);
        public float A(V a, int part, int row, int k) => a[part / _pieces * _aImage + row * _aRow + (part % _pieces * _chunk + k) * _aCol];
        public float B(V b, int part, int k, int col) => b[part / _pieces * _bImage + (part % _pieces * _chunk + k) * _bRow + col * _bCol];
        public float Start(V bias, int row) => _bias == 1 ? bias[row] : 0f;
        public int Target(int part, int row, int col) => part * _partSize + row * Cols + col;
    }

    /// <summary>The sizes of a convolution in a form that a kernel can take.</summary>
    internal readonly struct ConvGeometry(Conv2DShape s)
    {
        public readonly int InC = s.InC, InH = s.InH, InW = s.InW, OutC = s.OutC, KH = s.KH, KW = s.KW, SH = s.StrideH, SW = s.StrideW, PH = s.PadH, PW = s.PadW, DH = s.DilationH, DW = s.DilationW, OutH = s.OutH, OutW = s.OutW;
        public int InPixels => InH * InW;
        public int OutPixels => OutH * OutW;
        public int Taps => InC * KH * KW;

        /// <summary>What weight <paramref name="tap"/> sees for one pixel of the output: 0 outside the image.</summary>
        public float Seen(V x, int image, int tap, int pixel)
        {
            int h = pixel / OutW * SH - PH + tap / KW % KH * DH, w = pixel % OutW * SW - PW + tap % KW * DW;
            return h >= 0 && h < InH && w >= 0 && w < InW ? x[((image * InC + tap / (KH * KW)) * InH + h) * InW + w] : 0f;
        }
    }

    /// <summary>y[channel, pixel] = Σ weight[tap, channel] · seen(tap, pixel) + bias. A part is an image.</summary>
    internal readonly struct ConvForwardLayout(ConvGeometry g, bool bias = true) : IProductLayout
    {
        private readonly ConvGeometry _g = g;
        private readonly int _bias = bias ? 1 : 0;
        public int Rows => _g.OutC;
        public int Cols => _g.OutPixels;
        public int Reduction(int part) => _g.Taps;
        public float A(V weight, int part, int row, int k) => weight[k * _g.OutC + row];
        public float B(V x, int part, int k, int col) => _g.Seen(x, part, k, col);
        public float Start(V bias, int row) => _bias == 1 ? bias[row] : 0f;
        public int Target(int part, int row, int col) => (part * _g.OutC + row) * _g.OutPixels + col;
    }

    /// <summary>dWeight[tap, channel] = Σ seen(tap, pixel) · dy[channel, pixel], a piece of an image in each part; the parts are added up afterwards.</summary>
    internal readonly struct ConvWeightLayout(ConvGeometry g, int pieces, int chunk) : IProductLayout
    {
        private readonly ConvGeometry _g = g;
        private readonly int _pieces = pieces, _chunk = chunk;
        public int Rows => _g.Taps;
        public int Cols => _g.OutC;
        public int Reduction(int part) => XMath.Min(_chunk, _g.OutPixels - part % _pieces * _chunk);
        public float A(V x, int part, int row, int k) => _g.Seen(x, part / _pieces, row, part % _pieces * _chunk + k);
        public float B(V dy, int part, int k, int col) => dy[(part / _pieces * _g.OutC + col) * _g.OutPixels + part % _pieces * _chunk + k];
        public float Start(V bias, int row) => 0f;
        public int Target(int part, int row, int col) => (part * _g.Taps + row) * _g.OutC + col;
    }

    /// <summary>
    /// dx[channel, pixel] = Σ over the outputs that saw the pixel. With a stride, a pixel is seen by only some of the
    /// weights, and by which depends on its place within the stride: each such place is a part, and only its weights are summed.
    /// With a bias it is a transposed convolution.
    /// </summary>
    internal readonly struct ConvInputLayout(ConvGeometry g, bool bias = false) : IProductLayout
    {
        private readonly ConvGeometry _g = g;
        private readonly int _bias = bias ? 1 : 0;
        private readonly int _tapsH = (g.KH + g.SH - 1) / g.SH, _tapsW = (g.KW + g.SW - 1) / g.SW, _cellsH = (g.InH + g.SH - 1) / g.SH, _cellsW = (g.InW + g.SW - 1) / g.SW;
        public int Rows => _g.InC;
        public int Cols => _cellsH * _cellsW;
        public int Reduction(int part) => _g.OutC * _tapsH * _tapsW;
        private int PlaceH(int part) => part % (_g.SH * _g.SW) / _g.SW;
        private int PlaceW(int part) => part % _g.SW;
        private int TapH(int part, int k) => (PlaceH(part) + _g.PH) % _g.SH + k / _tapsW % _tapsH * _g.SH;
        private int TapW(int part, int k) => (PlaceW(part) + _g.PW) % _g.SW + k % _tapsW * _g.SW;

        public float A(V weight, int part, int row, int k)
        {
            int h = TapH(part, k), w = TapW(part, k);
            return h < _g.KH && w < _g.KW ? weight[((row * _g.KH + h) * _g.KW + w) * _g.OutC + k / (_tapsH * _tapsW)] : 0f;
        }

        public float B(V dy, int part, int k, int col)
        {
            int h = col / _cellsW * _g.SH + PlaceH(part) + _g.PH - TapH(part, k) * _g.DH, w = col % _cellsW * _g.SW + PlaceW(part) + _g.PW - TapW(part, k) * _g.DW;
            if (h < 0 || w < 0) return 0f;
            h /= _g.SH;
            w /= _g.SW;
            return h < _g.OutH && w < _g.OutW ? dy[((part / (_g.SH * _g.SW) * _g.OutC + k / (_tapsH * _tapsW)) * _g.OutH + h) * _g.OutW + w] : 0f;
        }

        public float Start(V bias, int row) => _bias == 1 ? bias[row] : 0f;

        public int Target(int part, int row, int col)
        {
            int h = col / _cellsW * _g.SH + PlaceH(part), w = col % _cellsW * _g.SW + PlaceW(part);
            return h < _g.InH && w < _g.InW ? ((part / (_g.SH * _g.SW) * _g.InC + row) * _g.InH + h) * _g.InW + w : -1;
        }
    }

    /// <summary>One step of AdamW, with what depends on the step already calculated.</summary>
    internal readonly struct AdamWStep(float learningRate, float shrink, float beta1, float beta2, float epsilon, float correction1, float correction2, float maxNorm)
    {
        public readonly float LearningRate = learningRate, Shrink = shrink, Beta1 = beta1, Beta2 = beta2, Epsilon = epsilon, Correction1 = correction1, Correction2 = correction2, MaxNorm = maxNorm;
    }

    private const int ProductTile = 4, ProductDepth = 8, ProductRows = 80, ProductCols = 64;
    private readonly Dictionary<object, Delegate> _graphKernels = [];

    // ILGPU.Algorithms gives the kernels exp and log, which CUDA has not by itself.
    internal static Context CreateContext(bool profile = false) => Context.Create(builder =>
    {
        builder.Default().EnableAlgorithms();
        if (profile) builder.Profiling();
    });

    /// <summary>A mark on the device in front of every launch: a kernel took the time from its mark to the next. Null without profiling.</summary>
    private readonly List<(string Kernel, ProfilingMarker At)>? _profile;

    internal const string BetweenKernels = "(loss out, batch in)";

    internal void Mark(string kernel) => _profile?.Add((kernel, _accelerator.DefaultStream.AddProfilingMarker()));

    /// <summary>
    /// What the kernels took since the last call, the longest first. It counts those of a <see cref="DeviceGraphTrainer"/>, and
    /// waits for the device. Reading a loss and uploading a batch have a line of their own, in which the device also waits for
    /// whatever the host does between two steps.
    /// </summary>
    public IReadOnlyList<(string Kernel, int Launches, double Milliseconds)> TakeProfile()
    {
        if (_profile is null) throw new InvalidOperationException("This backend was made without profiling.");
        lock (_lock)
        {
            if (_profile.Count == 0) return [];
            Mark("");
            var spans = _profile.Zip(_profile.Skip(1), (a, b) => (a.Kernel, Time: (b.At - a.At).TotalMilliseconds))
                .GroupBy(s => s.Kernel).Select(g => (g.Key, g.Count(), g.Sum(s => s.Time))).OrderByDescending(s => s.Item3).ToArray();
            foreach (var (_, at) in _profile) at.Dispose();
            _profile.Clear();
            return spans;
        }
    }

    private T Kernel<T>(object key, Func<Accelerator, T> load, string? label = null) where T : Delegate
    {
        if (_profile is not null) Mark(label ?? key.ToString()!);
        if (!_graphKernels.TryGetValue(key, out var kernel)) _graphKernels[key] = kernel = load(_accelerator);
        return (T)kernel;
    }

    /// <summary>
    /// All parts of a product at once. Every thread makes 4x4 results; a group is made as high as the matrix allows up
    /// to 80 rows, because a group that sticks out calculates for nothing.
    /// </summary>
    internal void Product<TLayout>(V a, V b, V bias, V c, TLayout layout, int parts) where TLayout : unmanaged, IProductLayout
    {
        var kernel = Kernel(typeof(TLayout), acc => acc.LoadStreamKernel<V, V, V, V, TLayout, Index2D>(Product_Kernel<TLayout>), _profile is null ? null : $"{typeof(TLayout).Name} {layout.Rows}x{layout.Cols}, {parts} parts");
        int high = Math.Min(ProductRows / ProductTile, (layout.Rows + ProductTile - 1) / ProductTile), wide = Math.Min(ProductCols / ProductTile, (layout.Cols + ProductTile - 1) / ProductTile);
        while (high * wide > _accelerator.MaxNumThreadsPerGroup)
            if (high > wide) high--; else wide--;
        var grid = new Index3D((layout.Cols + wide * ProductTile - 1) / (wide * ProductTile), (layout.Rows + high * ProductTile - 1) / (high * ProductTile), parts);
        kernel(new KernelConfig(grid, new Index3D(wide, high, 1)), a, b, bias, c, layout, new Index2D(wide, high));
    }

    private static void Product_Kernel<TLayout>(V a, V b, V bias, V c, TLayout layout, Index2D edge) where TLayout : unmanaged, IProductLayout
    {
        var As = SharedMemory.Allocate<float>(ProductRows * ProductDepth);
        var Bs = SharedMemory.Allocate<float>(ProductDepth * ProductCols);
        int blockRows = edge.Y * ProductTile, blockCols = edge.X * ProductTile, id = Group.IdxY * edge.X + Group.IdxX, threads = edge.X * edge.Y;
        int part = Grid.IdxZ, rowAt = Grid.IdxY * blockRows, colAt = Grid.IdxX * blockCols, red = layout.Reduction(part);
        int am = Group.IdxY * ProductTile, bn = Group.IdxX * ProductTile;
        // Named numbers and not an array, which ILGPU would put in slow memory.
        float c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0, c20 = 0, c21 = 0, c22 = 0, c23 = 0, c30 = 0, c31 = 0, c32 = 0, c33 = 0;
        for (int from = 0; from < red; from += ProductDepth)
        {
            for (int i = id; i < blockRows * ProductDepth; i += threads)
            {
                int row = rowAt + i / ProductDepth, k = from + i % ProductDepth;
                As[i] = row < layout.Rows && k < red ? layout.A(a, part, row, k) : 0f;
            }
            for (int i = id; i < ProductDepth * blockCols; i += threads)
            {
                int k = from + i / blockCols, col = colAt + i % blockCols;
                Bs[i] = k < red && col < layout.Cols ? layout.B(b, part, k, col) : 0f;
            }
            Group.Barrier();
            for (int k = 0; k < ProductDepth; k++)
            {
                float a0 = As[am * ProductDepth + k], a1 = As[(am + 1) * ProductDepth + k], a2 = As[(am + 2) * ProductDepth + k], a3 = As[(am + 3) * ProductDepth + k];
                int at = k * blockCols + bn;
                float b0 = Bs[at], b1 = Bs[at + 1], b2 = Bs[at + 2], b3 = Bs[at + 3];
                c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3;
                c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3;
                c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3;
                c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3;
            }
            Group.Barrier();
        }
        StoreRow(c, bias, layout, part, rowAt + am, colAt + bn, c00, c01, c02, c03);
        StoreRow(c, bias, layout, part, rowAt + am + 1, colAt + bn, c10, c11, c12, c13);
        StoreRow(c, bias, layout, part, rowAt + am + 2, colAt + bn, c20, c21, c22, c23);
        StoreRow(c, bias, layout, part, rowAt + am + 3, colAt + bn, c30, c31, c32, c33);
    }

    private static void StoreRow<TLayout>(V c, V bias, TLayout layout, int part, int row, int col, float v0, float v1, float v2, float v3) where TLayout : unmanaged, IProductLayout
    {
        if (row >= layout.Rows) return;
        float start = layout.Start(bias, row);
        StoreOne(c, layout, part, row, col, start + v0);
        StoreOne(c, layout, part, row, col + 1, start + v1);
        StoreOne(c, layout, part, row, col + 2, start + v2);
        StoreOne(c, layout, part, row, col + 3, start + v3);
    }

    private static void StoreOne<TLayout>(V c, TLayout layout, int part, int row, int col, float value) where TLayout : unmanaged, IProductLayout
    {
        if (col >= layout.Cols) return;
        int target = layout.Target(part, row, col);
        if (target >= 0) c[target] = value;
    }

    // ── adding up ──

    /// <summary><c>sum[i] = Σ parts[p · sum.Length + i]</c>.</summary>
    internal void SumParts(V parts, V sum) => Kernel(nameof(SumParts), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V>(SumParts_Kernel))((int)sum.Length, parts, sum);

    private static void SumParts_Kernel(Index1D i, V parts, V sum)
    {
        float s = 0f;
        for (int at = i; at < parts.IntLength; at += sum.IntLength) s += parts[at];
        sum[i] = s;
    }

    /// <summary>What to take of a row before adding it up.</summary>
    internal enum RowSum { Values, Squares, Products, SquaredDistance }

    /// <summary>
    /// The first step of adding up: <paramref name="height"/> threads share a block of width · height numbers (an image
    /// of one channel), and each takes every height-th of them. So neighbours read neighbouring numbers, which a card
    /// fetches at once; a thread with a row of its own takes many times as long. They add x, x², x·y, or
    /// (x − y[channel])². In two steps, a sum of many millions stays exact enough in 32 bits.
    /// </summary>
    internal void SumRows(V x, V y, V rows, int width, int height, RowSum what, int channels = 1)
        => Kernel(nameof(SumRows), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, V, int, int, Index2D>(SumRows_Kernel))((int)rows.Length, x, y, rows, width, (int)what, new Index2D(channels, height));

    private static void SumRows_Kernel(Index1D row, V x, V y, V rows, int width, int what, Index2D sizes)
    {
        int block = row / sizes.Y, from = block * sizes.Y * width + row % sizes.Y, to = XMath.Min((block + 1) * sizes.Y * width, x.IntLength);
        float s = 0f, mean = what == (int)RowSum.SquaredDistance ? y[block % sizes.X] : 0f;
        for (int i = from; i < to; i += sizes.Y)
        {
            float v = x[i];
            s += what == (int)RowSum.Values ? v : what == (int)RowSum.Squares ? v * v : what == (int)RowSum.Products ? v * y[i] : (v - mean) * (v - mean);
        }
        rows[row] = s;
    }

    /// <summary>Per channel the total of its rows in all images, times <paramref name="scale"/>.</summary>
    internal void SumChannels(V rows, V channels, int height, float scale)
        => Kernel(nameof(SumChannels), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, int, float>(SumChannels_Kernel))((int)channels.Length, rows, channels, height, scale);

    private static void SumChannels_Kernel(Index1D c, V rows, V channels, int height, float scale)
    {
        float s = 0f;
        for (int image = 0; image < rows.IntLength / (channels.IntLength * height); image++)
            for (int h = 0; h < height; h++) s += rows[(image * channels.IntLength + c) * height + h];
        channels[c] = s * scale;
    }

    // ── depthwise convolution ──

    internal void DepthwiseForward(V x, V weight, V bias, V y, ConvGeometry g)
        => Kernel(nameof(DepthwiseForward), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, ConvGeometry>(DepthwiseForward_Kernel))((int)y.Length, x, weight, bias, y, g);

    private static void DepthwiseForward_Kernel(Index1D i, V x, V weight, V bias, V y, ConvGeometry g)
    {
        int pixel = i % g.OutPixels, at = i / g.OutPixels, channel = at % g.InC, h0 = pixel / g.OutW * g.SH - g.PH, w0 = pixel % g.OutW * g.SW - g.PW;
        float s = 0f;
        for (int kh = 0; kh < g.KH; kh++)
        {
            int h = h0 + kh * g.DH;
            if (h < 0 || h >= g.InH) continue;
            for (int kw = 0; kw < g.KW; kw++)
            {
                int w = w0 + kw * g.DW;
                if (w >= 0 && w < g.InW) s += x[(at * g.InH + h) * g.InW + w] * weight[(channel * g.KH + kh) * g.KW + kw];
            }
        }
        y[i] = s + bias[channel];
    }

    internal void DepthwiseInput(V dy, V weight, V dx, ConvGeometry g)
    {
        // Without a stride no thread has to find out whether an output saw its pixel, which costs more than the sum itself.
        if (g.SH == 1 && g.SW == 1) Kernel("DepthwiseInputDense", acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, V, ConvGeometry>(DepthwiseInputDense_Kernel))((int)dx.Length, dy, weight, dx, g);
        else Kernel(nameof(DepthwiseInput), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, V, ConvGeometry>(DepthwiseInput_Kernel))((int)dx.Length, dy, weight, dx, g);
    }

    private static void DepthwiseInputDense_Kernel(Index1D i, V dy, V weight, V dx, ConvGeometry g)
    {
        int pixel = i % g.InPixels, at = i / g.InPixels, channel = at % g.InC, h0 = pixel / g.InW + g.PH, w0 = pixel % g.InW + g.PW;
        float s = 0f;
        for (int kh = 0; kh < g.KH; kh++)
        {
            int h = h0 - kh * g.DH;
            if (h < 0 || h >= g.OutH) continue;
            for (int kw = 0; kw < g.KW; kw++)
            {
                int w = w0 - kw * g.DW;
                if (w >= 0 && w < g.OutW) s += dy[(at * g.OutH + h) * g.OutW + w] * weight[(channel * g.KH + kh) * g.KW + kw];
            }
        }
        dx[i] = s;
    }

    private static void DepthwiseInput_Kernel(Index1D i, V dy, V weight, V dx, ConvGeometry g)
    {
        int pixel = i % g.InPixels, at = i / g.InPixels, channel = at % g.InC, h0 = pixel / g.InW + g.PH, w0 = pixel % g.InW + g.PW;
        float s = 0f;
        for (int kh = 0; kh < g.KH; kh++)
        {
            int h = h0 - kh * g.DH;
            if (h < 0 || h % g.SH != 0 || h / g.SH >= g.OutH) continue;
            for (int kw = 0; kw < g.KW; kw++)
            {
                int w = w0 - kw * g.DW;
                if (w >= 0 && w % g.SW == 0 && w / g.SW < g.OutW) s += dy[(at * g.OutH + h / g.SH) * g.OutW + w / g.SW] * weight[(channel * g.KH + kh) * g.KW + kw];
            }
        }
        dx[i] = s;
    }

    /// <summary>The gradient of the weights for each row of each image: <c>parts[image · outH + row][channel, tap]</c>, for <see cref="SumParts"/>.</summary>
    internal void DepthwiseWeight(V x, V dy, V parts, ConvGeometry g)
        => Kernel(nameof(DepthwiseWeight), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, V, ConvGeometry>(DepthwiseWeight_Kernel))((int)parts.Length, x, dy, parts, g);

    private static void DepthwiseWeight_Kernel(Index1D i, V x, V dy, V parts, ConvGeometry g)
    {
        int taps = g.KH * g.KW, all = g.InC * taps, row = i / all, at = row / g.OutH * g.InC + i % all / taps, tap = i % all % taps;
        int outRow = row % g.OutH, h = outRow * g.SH - g.PH + tap / g.KW * g.DH, shift = tap % g.KW * g.DW - g.PW;
        float s = 0f;
        if (h >= 0 && h < g.InH)
            for (int w = 0; w < g.OutW; w++)
            {
                int from = w * g.SW + shift;
                if (from >= 0 && from < g.InW) s += x[(at * g.InH + h) * g.InW + from] * dy[(at * g.OutH + outRow) * g.OutW + w];
            }
        parts[i] = s;
    }

    // ── batch normalization ──

    /// <summary>From the mean and the variance of the batch: the new running statistics, the variance as the unbiased one.</summary>
    internal void MoveStatistics(V mean, V variance, V runningMean, V runningVariance, float momentum, float unbiased)
        => Kernel(nameof(MoveStatistics), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, float, float>(MoveStatistics_Kernel))((int)mean.Length, mean, variance, runningMean, runningVariance, momentum, unbiased);

    private static void MoveStatistics_Kernel(Index1D c, V mean, V variance, V runningMean, V runningVariance, float momentum, float unbiased)
    {
        runningMean[c] = (1f - momentum) * runningMean[c] + momentum * mean[c];
        runningVariance[c] = (1f - momentum) * runningVariance[c] + momentum * unbiased * variance[c];
    }

    /// <summary>x̂ = (x − mean) / √(variance + ε).</summary>
    internal void Normalize(V x, V mean, V variance, V normalized, int pixels, float eps)
        => Kernel(nameof(Normalize), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, int, float>(Normalize_Kernel))((int)x.Length, x, mean, variance, normalized, pixels, eps);

    private static void Normalize_Kernel(Index1D i, V x, V mean, V variance, V normalized, int pixels, float eps)
    {
        int c = i / pixels % mean.IntLength;
        normalized[i] = (x[i] - mean[c]) / XMath.Sqrt(variance[c] + eps);
    }

    /// <summary><c>y = gamma · x + beta</c> per channel.</summary>
    internal void ScaleShift(V x, V gamma, V beta, V y, int pixels)
        => Kernel(nameof(ScaleShift), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, int>(ScaleShift_Kernel))((int)x.Length, x, gamma, beta, y, pixels);

    private static void ScaleShift_Kernel(Index1D i, V x, V gamma, V beta, V y, int pixels)
    {
        int c = i / pixels % gamma.IntLength;
        y[i] = x[i] * gamma[c] + beta[c];
    }

    /// <summary>The gradient of the input, in place of the gradient of the output. <paramref name="dGamma"/> and <paramref name="dBeta"/> are the sums over all of a channel.</summary>
    internal void NormBackward(V d, V normalized, V gamma, V variance, V dGamma, V dBeta, int pixels, float eps, float count)
        => Kernel(nameof(NormBackward), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, V, int, float, float>(NormBackward_Kernel))((int)d.Length, d, normalized, gamma, variance, dGamma, dBeta, pixels, eps, count);

    private static void NormBackward_Kernel(Index1D i, V d, V normalized, V gamma, V variance, V dGamma, V dBeta, int pixels, float eps, float count)
    {
        int c = i / pixels % gamma.IntLength;
        d[i] = gamma[c] / XMath.Sqrt(variance[c] + eps) * (d[i] - dBeta[c] / count - dGamma[c] / count * normalized[i]);
    }

    // ── group normalization ──

    /// <summary>Every channel times its own number, in place.</summary>
    internal void ScaleChannels(V d, V gamma, int pixels) => Kernel(nameof(ScaleChannels), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, int>(ScaleChannels_Kernel))((int)d.Length, d, gamma, pixels);
    private static void ScaleChannels_Kernel(Index1D i, V d, V gamma, int pixels) => d[i] *= gamma[i / pixels % gamma.IntLength];

    /// <summary>The gradient of the input, in place of that of the normalized numbers. <paramref name="mean"/> and <paramref name="slope"/> are per example and group.</summary>
    internal void GroupBackward(V d, V normalized, V variance, V mean, V slope, int size, float eps)
        => Kernel(nameof(GroupBackward), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, int, float>(GroupBackward_Kernel))((int)d.Length, d, normalized, variance, mean, slope, size, eps);

    private static void GroupBackward_Kernel(Index1D i, V d, V normalized, V variance, V mean, V slope, int size, float eps)
    {
        int g = i / size;
        d[i] = (d[i] - mean[g] - slope[g] * normalized[i]) / XMath.Sqrt(variance[g] + eps);
    }

    // ── one number at a time ──

    internal void AddTo(V a, V b, V sum) => Kernel(nameof(AddTo), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, V>(AddTo_Kernel))((int)sum.Length, a, b, sum);
    private static void AddTo_Kernel(Index1D i, V a, V b, V sum) => sum[i] = a[i] + b[i];

    internal void ReluTo(V x, V y) => Kernel(nameof(ReluTo), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V>(ReluTo_Kernel))((int)x.Length, x, y);
    private static void ReluTo_Kernel(Index1D i, V x, V y) => y[i] = x[i] > 0f ? x[i] : 0f;

    internal void MulTo(V a, V b, V product) => Kernel(nameof(MulTo), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, V>(MulTo_Kernel))((int)product.Length, a, b, product);
    private static void MulTo_Kernel(Index1D i, V a, V b, V product) => product[i] = a[i] * b[i];

    internal void SigmoidTo(V x, V y) => Kernel(nameof(SigmoidTo), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V>(SigmoidTo_Kernel))((int)x.Length, x, y);
    private static void SigmoidTo_Kernel(Index1D i, V x, V y) => y[i] = 1f / (1f + XMath.Exp(-x[i]));

    /// <summary>In place, from the result of the sigmoid.</summary>
    internal void SigmoidBackward(V d, V y) => Kernel(nameof(SigmoidBackward), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V>(SigmoidBackward_Kernel))((int)d.Length, d, y);
    private static void SigmoidBackward_Kernel(Index1D i, V d, V y) => d[i] *= y[i] * (1f - y[i]);

    internal void TanhTo(V x, V y) => Kernel(nameof(TanhTo), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V>(TanhTo_Kernel))((int)x.Length, x, y);
    private static void TanhTo_Kernel(Index1D i, V x, V y) => y[i] = XMath.Tanh(x[i]);

    /// <summary>In place, from the result of the tangent.</summary>
    internal void TanhBackward(V d, V y) => Kernel(nameof(TanhBackward), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V>(TanhBackward_Kernel))((int)d.Length, d, y);
    private static void TanhBackward_Kernel(Index1D i, V d, V y) => d[i] *= 1f - y[i] * y[i];

    /// <summary>
    /// Copies <paramref name="size"/> numbers of every example. The two sides may lie differently: an example starts every
    /// <c>Stride</c> numbers, and the block <c>At</c> numbers further.
    /// </summary>
    internal void CopyBlocks(V from, int fromStride, int fromAt, V to, int toStride, int toAt, int size, int examples)
        => Kernel(nameof(CopyBlocks), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, int, Index2D, Index2D>(CopyBlocks_Kernel))(size * examples, from, to, size, new Index2D(fromStride, fromAt), new Index2D(toStride, toAt));

    private static void CopyBlocks_Kernel(Index1D i, V from, V to, int size, Index2D source, Index2D target)
        => to[i / size * target.X + target.Y + i % size] = from[i / size * source.X + source.Y + i % size];

    /// <summary>[C, W] at every row of an image.</summary>
    internal void AddOffset(V x, V offset, V y, int height, int width)
        => Kernel(nameof(AddOffset), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, V, int, int>(AddOffset_Kernel))((int)x.Length, x, offset, y, height, width);

    private static void AddOffset_Kernel(Index1D i, V x, V offset, V y, int height, int width)
        => y[i] = x[i] + offset[i / (height * width) % (offset.IntLength / width) * width + i % width];

    internal void OffsetBackward(V d, V dOffset, int height, int width)
        => Kernel(nameof(OffsetBackward), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, int, int>(OffsetBackward_Kernel))((int)dOffset.Length, d, dOffset, height, width);

    private static void OffsetBackward_Kernel(Index1D i, V d, V dOffset, int height, int width)
    {
        int channels = dOffset.IntLength / width;
        float s = 0f;
        for (int image = 0; image < d.IntLength / (channels * height * width); image++)
            for (int h = 0; h < height; h++) s += d[((image * channels + i / width) * height + h) * width + i % width];
        dOffset[i] = s;
    }

    /// <summary>
    /// The first step of adding up columns: <c>parts[p · width + column]</c> is the sum over the rows of part p. With one step only
    /// as many threads as there are columns would work, each on a very long sum.
    /// </summary>
    internal void SumColumns(V x, V parts, int width, int rowsPerPart)
        => Kernel(nameof(SumColumns), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, int, int>(SumColumns_Kernel))((int)parts.Length, x, parts, width, rowsPerPart);

    private static void SumColumns_Kernel(Index1D i, V x, V parts, int width, int rowsPerPart)
    {
        int block = width * rowsPerPart, part = i / width, to = XMath.Min((part + 1) * block, x.IntLength);
        float s = 0f;
        for (int at = part * block + i % width; at < to; at += width) s += x[at];
        parts[i] = s;
    }

    internal void ScaleBy(V x, float factor) => Kernel(nameof(ScaleBy), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, float>(ScaleBy_Kernel))((int)x.Length, x, factor);
    private static void ScaleBy_Kernel(Index1D i, V x, float factor) => x[i] *= factor;

    /// <summary>The absolute (<paramref name="squared"/> 0) or squared difference of each element, and its gradient times <paramref name="factor"/> and divided by the number of elements.</summary>
    internal void Difference(V x, V targets, V weights, V loss, V gradient, int squared, float factor)
        => Kernel(nameof(Difference), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, int, float>(Difference_Kernel))((int)x.Length, x, targets, weights, loss, gradient, squared, factor);

    private static void Difference_Kernel(Index1D i, V x, V targets, V weights, V loss, V gradient, int squared, float factor)
    {
        float d = x[i] - targets[i], w = weights[i];
        loss[i] = w * (squared == 1 ? d * d : XMath.Abs(d));
        gradient[i] = factor * (w * (squared == 1 ? 2f * d : d > 0f ? 1f : d < 0f ? -1f : 0f) / x.IntLength);
    }

    /// <summary>The loss of each element, and its gradient times <paramref name="factor"/> and divided by the number of elements. Neither overflows, however large the logit.</summary>
    internal void Bce(V logits, V targets, V weights, V loss, V gradient, float factor)
        => Kernel(nameof(Bce), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, float>(Bce_Kernel))((int)logits.Length, logits, targets, weights, loss, gradient, factor);

    private static void Bce_Kernel(Index1D i, V logits, V targets, V weights, V loss, V gradient, float factor)
    {
        float x = logits[i], y = targets[i], w = weights[i], e = XMath.Exp(-XMath.Abs(x));
        loss[i] = w * (XMath.Max(x, 0f) - x * y + XMath.Log(1f + e));
        gradient[i] = factor * (w * ((x >= 0f ? 1f / (1f + e) : e / (1f + e)) - y) / logits.IntLength);
    }

    /// <summary>AdamW over all parameters at once; the gradient is first scaled down to the largest norm, from its squared norm on the card.</summary>
    internal void AdamWUpdate(V weights, V gradient, V m, V v, V squaredNorm, AdamWStep step)
        => Kernel(nameof(AdamWUpdate), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, AdamWStep>(AdamWUpdate_Kernel))((int)gradient.Length, weights, gradient, m, v, squaredNorm, step);

    private static void AdamWUpdate_Kernel(Index1D i, V weights, V gradient, V m, V v, V squaredNorm, AdamWStep s)
    {
        float norm = XMath.Sqrt(squaredNorm[0]), g = gradient[i];
        if (norm > s.MaxNorm) g *= s.MaxNorm / (norm + 1e-6f);
        m[i] = s.Beta1 * m[i] + (1f - s.Beta1) * g;
        v[i] = s.Beta2 * v[i] + (1f - s.Beta2) * g * g;
        weights[i] = weights[i] * s.Shrink - s.LearningRate * (m[i] / s.Correction1) / (XMath.Sqrt(v[i] / s.Correction2) + s.Epsilon);
    }

    /// <summary><c>average = decay · average + (1 − decay) · values</c>.</summary>
    internal void MoveAverage(V average, V values, float decay)
        => Kernel(nameof(MoveAverage), acc => acc.LoadAutoGroupedStreamKernel<Index1D, V, V, float>(MoveAverage_Kernel))((int)average.Length, average, values, decay);

    private static void MoveAverage_Kernel(Index1D i, V average, V values, float decay) => average[i] = decay * average[i] + (1f - decay) * values[i];
}
