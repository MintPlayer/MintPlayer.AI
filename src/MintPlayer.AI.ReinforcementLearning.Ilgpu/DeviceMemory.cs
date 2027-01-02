using System.Runtime.InteropServices;
using ILGPU.Runtime.Cuda;

namespace MintPlayer.AI.ReinforcementLearning.Ilgpu;

/// <summary>What a network takes on the device, in bytes. See <see cref="DeviceGraphTrainer.Measure"/>.</summary>
/// <param name="Weights">With the running statistics.</param>
/// <param name="Gradients">Of the weights, twice: a step with several batches adds them up.</param>
/// <param name="Moments">What the optimizer remembers of each weight.</param>
/// <param name="Average">The running average of the weights.</param>
/// <param name="Intermediate">The results of the layers and their gradients, for one batch, with the <paramref name="Tables"/>.</param>
/// <param name="Tables">The part of <paramref name="Intermediate"/> that holds the tables of attention.</param>
public sealed record DeviceMemory(long Weights, long Gradients, long Moments, long Average, long Intermediate, long Tables)
{
    public long Total => Weights + Gradients + Moments + Average + Intermediate;

    public override string ToString()
        => $"{In(Total)}: {In(Intermediate)} for the results of the layers{(Tables > 0 ? $" ({In(Tables)} of it for the tables of attention)" : "")}, {In(Weights)} for weights, {In(Gradients)} for their gradients, {In(Moments)} for the optimizer and {In(Average)} for the average";

    private static string In(long bytes) => bytes >= 1L << 30 ? FormattableString.Invariant($"{bytes / (double)(1L << 30):0.00} GB") : FormattableString.Invariant($"{bytes / (double)(1L << 20):0.0} MB");

    /// <summary>Says no before anything is taken that does not fit.</summary>
    internal void Check(long? free, int batch)
    {
        if (free is { } room && Total > room) throw new InvalidOperationException($"This network does not fit on the device with a batch of {batch}. {In(room)} is free, and it needs {this}. Use a smaller batch and add up the gradients of several, half precision, or a smaller network.");
    }

    /// <summary>
    /// Says no when the memory was taken somewhere else: Windows can give a program ordinary memory instead of that of the card, without an error, and
    /// then every step takes many times as long.
    /// </summary>
    internal void Confirm(long? before, long? after, int batch)
    {
        const long small = 64L << 20; // other programs take and give back such amounts all the time
        long least = Total - Total / 10 - small;
        if (least > 0 && before is { } b && after is { } a && b - a < least)
            throw new InvalidOperationException($"The device gave {In(Total)} for a batch of {batch}, but its free memory went from {In(b)} to {In(a)}, so a part of it is probably ordinary memory, which is many times as slow. Is another program using the card?");
    }
}

public sealed partial class IlgpuBackend
{
    /// <summary>Bytes that the card has free now, or null when that is not known (another kind of device). Tests put something else here.</summary>
    internal Func<long?> FreeMemory { get => _freeMemory ?? AskFreeMemory; set => _freeMemory = value; }
    private Func<long?>? _freeMemory;

    private unsafe long? AskFreeMemory()
    {
        // ILGPU has no function for it.
        if (_accelerator is not CudaAccelerator cuda || !NativeLibrary.TryLoad(OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1", out nint driver)) return null;
        if (!NativeLibrary.TryGetExport(driver, "cuMemGetInfo_v2", out nint function)) return null;
        using var bound = cuda.BindScoped();
        nuint free, total;
        return ((delegate* unmanaged<nuint*, nuint*, int>)function)(&free, &total) == 0 ? (long)free : null;
    }
}
