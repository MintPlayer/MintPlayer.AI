using System.Runtime.InteropServices;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using D = ILGPU.Stride1D.Dense;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace MintPlayer.AI.ReinforcementLearning.Ilgpu;

/// <summary>
/// NVIDIA's own libraries, cuBLAS and cuDNN, for the matrix products and convolutions of a <see cref="DeviceGraphTrainer"/>: they use
/// the tensor cores of the card, which kernels of ours cannot reach, and are several times as fast. They are not part of
/// this package. Install them, or point to those of a PyTorch installation (<c>site-packages/torch/lib</c>). They are loaded once per
/// process, from the first folder that is asked for. Tested on Windows with cuBLAS 12 and cuDNN 9.
/// </summary>
/// <param name="Folder">Where the files of both are.</param>
/// <param name="FullPrecision">
/// False lets the libraries round the numbers that go into a product to 19 bits (TF32), as PyTorch does by default in its
/// convolutions; a result is then off by about 0.03%. True keeps all 32 bits, and is slower. With <see cref="DeviceTrainingOptions.HalfPrecision"/> it makes a difference for attention only, whose tables have 32 bits.
/// </param>
public sealed record NvidiaLibraries(string Folder, bool FullPrecision = false);

// The binding (PLAN M77.10). It works on the memory and the stream of ILGPU, so its calls wait for the kernels before them, and the
// kernels after them wait for it.
public sealed partial class IlgpuBackend
{
    private readonly Dictionary<bool, NvidiaCalls> _nvidia = [];

    /// <summary>The libraries, loaded now if they were not yet. Refuses clearly instead of quietly running something slower.</summary>
    internal NvidiaCalls Nvidia(NvidiaLibraries libraries)
    {
        if (_accelerator is not CudaAccelerator cuda) throw new NotSupportedException($"NVIDIA's libraries need an NVIDIA card; this backend runs on {_accelerator.Name}.");
        if (!_nvidia.TryGetValue(libraries.FullPrecision, out var calls)) _nvidia[libraries.FullPrecision] = calls = new NvidiaCalls(this, cuda, libraries);
        return calls;
    }

    /// <summary><c>to[column, row] = from[row, column]</c>. The libraries have the outputs of a weight first.</summary>
    internal void Turn<TFrom, T>(ArrayView1D<TFrom, D> from, ArrayView1D<T, D> to, int columns) where TFrom : unmanaged, INumber<TFrom> where T : unmanaged, INumber<T>
        => Kernel(("Turn", typeof(TFrom), typeof(T)), acc => acc.LoadAutoGroupedStreamKernel<ILGPU.Index1D, ArrayView1D<TFrom, D>, ArrayView1D<T, D>, int>(Turn_Kernel<TFrom, T>), "Turn")((int)to.Length, from, to, columns);

    private static void Turn_Kernel<TFrom, T>(ILGPU.Index1D i, ArrayView1D<TFrom, D> from, ArrayView1D<T, D> to, int columns) where TFrom : unmanaged, INumber<TFrom> where T : unmanaged, INumber<T>
    {
        int rows = from.IntLength / columns;
        to[i] = default(T).Of(from[i % rows * columns + i / rows].Value);
    }

    /// <summary>What to calculate of a convolution from the other two: its output, or the gradient of its input or weight.</summary>
    internal enum Side { Output, Input, Weight }

    internal sealed class NvidiaCalls : IDisposable
    {
        private readonly IlgpuBackend _backend;
        private readonly CudaAccelerator _accelerator;
        private readonly bool _full;
        private readonly nint _blas, _dnn;

        public NvidiaCalls(IlgpuBackend backend, CudaAccelerator accelerator, NvidiaLibraries libraries)
        {
            (_backend, _accelerator, _full) = (backend, accelerator, libraries.FullPrecision);
            Native.Load(libraries.Folder);
            using var bound = accelerator.BindScoped();
            nint stream = ((CudaStream)accelerator.DefaultStream).StreamPtr;
            Native.Blas(Native.cublasCreate_v2(out _blas));
            Native.Blas(Native.cublasSetStream_v2(_blas, stream));
            Native.Dnn(Native.cudnnCreate(out _dnn));
            Native.Dnn(Native.cudnnSetStream(_dnn, stream));
        }

        // What both libraries call 32 and 16 bits. With 16 they still add up in 32.
        private static int Kind<T>() => typeof(T) == typeof(Small) ? 2 : 0;

        private static nint At<T>(ArrayView1D<T, D> view) where T : unmanaged => view.BaseView.LoadEffectiveAddressAsPtr();

        /// <summary>
        /// <c>c = a · b</c> for each part, in the way of cuBLAS: the numbers of a <i>column</i> lie next to each other, <c>ld</c> is the
        /// distance between columns, and <c>next</c> that between parts.
        /// </summary>
        public unsafe void Product<T>((ArrayView1D<T, D> At, bool Turned, int Ld, long Next) a, (ArrayView1D<T, D> At, bool Turned, int Ld, long Next) b, (ArrayView1D<T, D> At, int Ld, long Next) c, int rows, int cols, int red, int parts) where T : unmanaged
        {
            _backend.Mark("cuBLAS product");
            using var bound = _accelerator.BindScoped();
            float one = 1f, zero = 0f;
            Native.Blas(Native.cublasGemmStridedBatchedEx(_blas, a.Turned ? 1 : 0, b.Turned ? 1 : 0, rows, cols, red, (nint)(&one), At(a.At), Kind<T>(), a.Ld, a.Next, At(b.At), Kind<T>(), b.Ld, b.Next, (nint)(&zero), At(c.At), Kind<T>(), c.Ld, c.Next, parts, _full || Kind<T>() == 2 ? 68 : 77, 0));
        }

        public Convolution Plan<T>(Conv2DShape shape, int batch, Side side) => new(this, shape, batch, side, Kind<T>());

        public void Dispose()
        {
            using var bound = _accelerator.BindScoped();
            Native.cublasDestroy_v2(_blas);
            Native.cudnnDestroy(_dnn);
        }

        /// <summary>One convolution in one direction, with the method that cuDNN chose for it. The weight is [outputs, inputs, height, width].</summary>
        internal sealed class Convolution : IDisposable
        {
            private readonly NvidiaCalls _calls;
            private readonly Side _side;
            private readonly nint _x, _y, _weight, _convolution;
            private readonly int _method;
            private readonly nuint _workspace;

            /// <summary>Floats that it needs to work in.</summary>
            public long Workspace => Math.Max(1, ((long)_workspace + 3) / 4);

            public unsafe Convolution(NvidiaCalls calls, Conv2DShape s, int batch, Side side, int kind)
            {
                (_calls, _side) = (calls, side);
                using var bound = calls._accelerator.BindScoped();
                Native.Dnn(Native.cudnnCreateTensorDescriptor(out _x));
                Native.Dnn(Native.cudnnSetTensor4dDescriptor(_x, 0, kind, batch, s.InC, s.InH, s.InW));
                Native.Dnn(Native.cudnnCreateTensorDescriptor(out _y));
                Native.Dnn(Native.cudnnSetTensor4dDescriptor(_y, 0, kind, batch, s.OutC, s.OutH, s.OutW));
                Native.Dnn(Native.cudnnCreateFilterDescriptor(out _weight));
                Native.Dnn(Native.cudnnSetFilter4dDescriptor(_weight, kind, 0, s.OutC, s.InC, s.KH, s.KW));
                Native.Dnn(Native.cudnnCreateConvolutionDescriptor(out _convolution));
                Native.Dnn(Native.cudnnSetConvolutionNdDescriptor(_convolution, 2, [s.PadH, s.PadW], [s.StrideH, s.StrideW], [s.DilationH, s.DilationW], 1, 0));
                Native.Dnn(Native.cudnnSetConvolutionMathType(_convolution, kind == 2 ? 1 : calls._full ? 3 : 0));

                // cuDNN 9 writes 48 bytes here, more than the fields that its documentation shows; too little room corrupts memory silently.
                byte* answer = stackalloc byte[1024];
                new Span<byte>(answer, 1024).Clear();
                Native.Dnn(side switch
                {
                    Side.Output => Native.cudnnGetConvolutionForwardAlgorithm_v7(calls._dnn, _x, _weight, _convolution, _y, 1, out _, (nint)answer),
                    Side.Input => Native.cudnnGetConvolutionBackwardDataAlgorithm_v7(calls._dnn, _weight, _y, _convolution, _x, 1, out _, (nint)answer),
                    _ => Native.cudnnGetConvolutionBackwardFilterAlgorithm_v7(calls._dnn, _x, _y, _convolution, _weight, 1, out _, (nint)answer),
                });
                _method = *(int*)answer;
                Native.Dnn(Native.cudnnSetConvolutionMathType(_convolution, *(int*)(answer + 24)));
                Native.Dnn(side switch
                {
                    Side.Output => Native.cudnnGetConvolutionForwardWorkspaceSize(calls._dnn, _x, _weight, _convolution, _y, _method, out _workspace),
                    Side.Input => Native.cudnnGetConvolutionBackwardDataWorkspaceSize(calls._dnn, _weight, _y, _convolution, _x, _method, out _workspace),
                    _ => Native.cudnnGetConvolutionBackwardFilterWorkspaceSize(calls._dnn, _x, _y, _convolution, _weight, _method, out _workspace),
                });
            }

            /// <summary>Writes the one of the three that it was made for.</summary>
            public unsafe void Run<T>(ArrayView1D<T, D> x, ArrayView1D<T, D> weight, ArrayView1D<T, D> y, V work) where T : unmanaged
            {
                _calls._backend.Mark(_side switch { Side.Output => "cuDNN output", Side.Input => "cuDNN input gradient", _ => "cuDNN weight gradient" });
                using var bound = _calls._accelerator.BindScoped();
                float one = 1f, zero = 0f;
                nint a = (nint)(&one), b = (nint)(&zero);
                Native.Dnn(_side switch
                {
                    Side.Output => Native.cudnnConvolutionForward(_calls._dnn, a, _x, At(x), _weight, At(weight), _convolution, _method, At(work), _workspace, b, _y, At(y)),
                    Side.Input => Native.cudnnConvolutionBackwardData(_calls._dnn, a, _weight, At(weight), _y, At(y), _convolution, _method, At(work), _workspace, b, _x, At(x)),
                    _ => Native.cudnnConvolutionBackwardFilter(_calls._dnn, a, _x, At(x), _y, At(y), _convolution, _method, At(work), _workspace, b, _weight, At(weight)),
                });
            }

            public void Dispose()
            {
                Native.cudnnDestroyConvolutionDescriptor(_convolution);
                Native.cudnnDestroyFilterDescriptor(_weight);
                Native.cudnnDestroyTensorDescriptor(_x);
                Native.cudnnDestroyTensorDescriptor(_y);
            }
        }
    }

    private static class Native
    {
        private const string BlasName = "mintplayer-cublas", DnnName = "mintplayer-cudnn";
        private static readonly object Gate = new();
        private static nint _blas, _dnn;

        public static void Load(string folder)
        {
            lock (Gate)
            {
                if (_dnn != 0) return;
                if (!Directory.Exists(folder)) throw new DirectoryNotFoundException($"There is no folder '{folder}' with NVIDIA's libraries.");
                string blas = Find("cublas64_*.dll", "libcublas.so*", "cuBLAS"), dnn = Find("cudnn64_*.dll", "libcudnn.so*", "cuDNN");
                _blas = NativeLibrary.Load(blas);
                // cuDNN looks for its other files by name when it needs them; it finds those that are loaded already.
                foreach (string part in Files("cudnn*.dll", "libcudnn_*.so*")) NativeLibrary.TryLoad(part, out _);
                nint loaded = NativeLibrary.Load(dnn);
                NativeLibrary.SetDllImportResolver(typeof(Native).Assembly, (name, _, _) => name switch { BlasName => _blas, DnnName => _dnn, _ => 0 });
                _dnn = loaded;
            }

            string[] Files(string windows, string linux) => [.. Directory.GetFiles(folder, OperatingSystem.IsWindows() ? windows : linux).Order()];
            string Find(string windows, string linux, string what) => Files(windows, linux).LastOrDefault() ?? throw new FileNotFoundException($"{what} is not in '{folder}'.");
        }

        public static void Blas(int status)
        {
            if (status != 0) throw new InvalidOperationException($"cuBLAS refused with status {status}.");
        }

        public static void Dnn(int status)
        {
            if (status != 0) throw new InvalidOperationException($"cuDNN refused with status {status}.");
        }

        [DllImport(BlasName)] public static extern int cublasCreate_v2(out nint handle);
        [DllImport(BlasName)] public static extern int cublasDestroy_v2(nint handle);
        [DllImport(BlasName)] public static extern int cublasSetStream_v2(nint handle, nint stream);
        [DllImport(BlasName)] public static extern int cublasGemmStridedBatchedEx(nint handle, int turnA, int turnB, int m, int n, int k, nint alpha, nint a, int typeA, int lda, long nextA, nint b, int typeB, int ldb, long nextB, nint beta, nint c, int typeC, int ldc, long nextC, int parts, int computeType, int flags);

        [DllImport(DnnName)] public static extern int cudnnCreate(out nint handle);
        [DllImport(DnnName)] public static extern int cudnnDestroy(nint handle);
        [DllImport(DnnName)] public static extern int cudnnSetStream(nint handle, nint stream);
        [DllImport(DnnName)] public static extern int cudnnCreateTensorDescriptor(out nint descriptor);
        [DllImport(DnnName)] public static extern int cudnnDestroyTensorDescriptor(nint descriptor);
        [DllImport(DnnName)] public static extern int cudnnSetTensor4dDescriptor(nint descriptor, int format, int type, int n, int c, int h, int w);
        [DllImport(DnnName)] public static extern int cudnnCreateFilterDescriptor(out nint descriptor);
        [DllImport(DnnName)] public static extern int cudnnDestroyFilterDescriptor(nint descriptor);
        [DllImport(DnnName)] public static extern int cudnnSetFilter4dDescriptor(nint descriptor, int type, int format, int outputs, int inputs, int h, int w);
        [DllImport(DnnName)] public static extern int cudnnCreateConvolutionDescriptor(out nint descriptor);
        [DllImport(DnnName)] public static extern int cudnnDestroyConvolutionDescriptor(nint descriptor);
        [DllImport(DnnName)] public static extern int cudnnSetConvolutionNdDescriptor(nint descriptor, int dimensions, int[] pad, int[] stride, int[] dilation, int mode, int type);
        [DllImport(DnnName)] public static extern int cudnnSetConvolutionMathType(nint descriptor, int math);
        [DllImport(DnnName)] public static extern int cudnnGetConvolutionForwardAlgorithm_v7(nint handle, nint x, nint w, nint conv, nint y, int max, out int got, nint answers);
        [DllImport(DnnName)] public static extern int cudnnGetConvolutionBackwardDataAlgorithm_v7(nint handle, nint w, nint dy, nint conv, nint dx, int max, out int got, nint answers);
        [DllImport(DnnName)] public static extern int cudnnGetConvolutionBackwardFilterAlgorithm_v7(nint handle, nint x, nint dy, nint conv, nint dw, int max, out int got, nint answers);
        [DllImport(DnnName)] public static extern int cudnnGetConvolutionForwardWorkspaceSize(nint handle, nint x, nint w, nint conv, nint y, int method, out nuint size);
        [DllImport(DnnName)] public static extern int cudnnGetConvolutionBackwardDataWorkspaceSize(nint handle, nint w, nint dy, nint conv, nint dx, int method, out nuint size);
        [DllImport(DnnName)] public static extern int cudnnGetConvolutionBackwardFilterWorkspaceSize(nint handle, nint x, nint dy, nint conv, nint dw, int method, out nuint size);
        [DllImport(DnnName)] public static extern int cudnnConvolutionForward(nint handle, nint alpha, nint xd, nint x, nint wd, nint w, nint conv, int method, nint work, nuint size, nint beta, nint yd, nint y);
        [DllImport(DnnName)] public static extern int cudnnConvolutionBackwardData(nint handle, nint alpha, nint wd, nint w, nint dyd, nint dy, nint conv, int method, nint work, nuint size, nint beta, nint dxd, nint dx);
        [DllImport(DnnName)] public static extern int cudnnConvolutionBackwardFilter(nint handle, nint alpha, nint xd, nint x, nint dyd, nint dy, nint conv, int method, nint work, nuint size, nint beta, nint dwd, nint dw);
    }
}
