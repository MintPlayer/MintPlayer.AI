namespace MintPlayer.AI.ReinforcementLearning.Core.Numerics;

/// <summary>
/// What made a tensor: the kind of operation and its settings, without the numbers. The autograd does not need it (it
/// has its closures); it is for code that reads a recorded graph, such as the trainer that compiles one for the GPU.
/// An operation without a description works as always, but such a reader has to refuse it.
/// </summary>
public abstract record TensorOp;

/// <summary>Elementwise sum. Parents: a, b.</summary>
public sealed record AddOp : TensorOp;

/// <summary>Elementwise max(x, 0). Parent: x.</summary>
public sealed record ReluOp : TensorOp;

/// <summary>Elementwise product. Parents: a, b.</summary>
public sealed record MulOp : TensorOp;

/// <summary>Elementwise 1 / (1 + exp(−x)). Parent: x.</summary>
public sealed record SigmoidOp : TensorOp;

/// <summary>Elementwise hyperbolic tangent. Parent: x.</summary>
public sealed record TanhOp : TensorOp;

/// <summary>Elementwise x · Φ(x), in the exact form with the error function. Parent: x.</summary>
public sealed record GeluOp : TensorOp;

/// <summary>The channels of b behind those of a. Parents: a, b.</summary>
public sealed record ConcatOp(int ChannelsA, int ChannelsB, int Height, int Width) : TensorOp;

/// <summary><paramref name="Count"/> channels of an image, beginning with <paramref name="From"/>. Parent: x.</summary>
public sealed record SliceOp(int From, int Count, int Channels, int Height, int Width) : TensorOp;

/// <summary>The same numbers with other sizes; the batch stays in front and is not in <paramref name="Shape"/>. Parent: x.</summary>
public sealed record ReshapeOp(IReadOnlyList<int> Shape) : TensorOp;

/// <summary>Another order of the axes of each example: axis k of the result is axis <c>Order[k]</c> of <paramref name="Shape"/>. Parent: x.</summary>
public sealed record PermuteOp(IReadOnlyList<int> Shape, IReadOnlyList<int> Order) : TensorOp;

/// <summary>A transposed convolution. Parents: input, weight, bias.</summary>
public sealed record ConvTransposeOp(ConvTranspose2DShape Shape) : TensorOp;

/// <summary>A convolution. Parents: input, weight, bias.</summary>
public sealed record ConvOp(Conv2DShape Shape, bool Depthwise) : TensorOp;

/// <summary>Normalization per channel. Parents: input, gamma, beta. The statistics are changed by training, and read without it.</summary>
public sealed record BatchNormOp(int Channels, int Pixels, float Epsilon, float Momentum, bool Training, Tensor RunningMean, Tensor RunningVariance) : TensorOp;

/// <summary>A learned [C, W] added at every row of an image. Parents: input, offset.</summary>
public sealed record ChannelOffsetOp(int Channels, int Height, int Width) : TensorOp;

/// <summary>A matrix along the width of an image, the same for every channel and row. Parents: input, weight, bias.</summary>
public sealed record WidthLinearOp(int Channels, int Height, int Width, int OutWidth) : TensorOp;

/// <summary>A matrix for each band along the width of an image, the same for every channel and row. Parents: input, weight (the matrices behind each other), bias.</summary>
public sealed record BandLinearOp(IReadOnlyList<int> InSizes, IReadOnlyList<int> OutSizes, int Channels, int Height) : TensorOp
{
    public int Width { get; } = InSizes.Sum();
    public int OutWidth { get; } = OutSizes.Sum();

    /// <summary>Each band: its sizes, and where it begins in a row that goes in, in one that comes out, and in the weight.</summary>
    public IEnumerable<(int In, int Out, int InAt, int OutAt, int WeightAt)> Bands()
    {
        int inAt = 0, outAt = 0, weightAt = 0;
        for (int i = 0; i < InSizes.Count; i++)
        {
            yield return (InSizes[i], OutSizes[i], inAt, outAt, weightAt);
            (inAt, outAt, weightAt) = (inAt + InSizes[i], outAt + OutSizes[i], weightAt + InSizes[i] * OutSizes[i]);
        }
    }
}

/// <summary>Normalization per example and group of channels. Parents: input, gamma, beta.</summary>
public sealed record GroupNormOp(int Groups, int Channels, int Pixels, float Epsilon) : TensorOp;

/// <summary>Every place of an image divided by the size of its channels together. Parents: input, gamma.</summary>
public sealed record RmsNormOp(int Channels, int Pixels, float Epsilon) : TensorOp;

/// <summary>Every row of an image divided by its size, for each band of columns apart. Parents: input, gamma.</summary>
public sealed record BandRmsNormOp(IReadOnlyList<int> Sizes, int Channels, int Height, float Epsilon) : TensorOp
{
    public int Width { get; } = Sizes.Sum();
}

/// <summary>Attention along the width of images, each row apart. Parents: questions, keys, values. See <see cref="Tensor.Attention"/>.</summary>
public sealed record AttentionOp(int Heads, int Channels, int Height, int Width, float? RotaryBase) : TensorOp
{
    /// <summary>Numbers of one head.</summary>
    public int Size => Channels / Heads;

    /// <summary>What a score is multiplied with.</summary>
    public float Scale => (float)(1 / Math.Sqrt(Size));

    /// <summary>The cosine and sine of each turn, for every pair of numbers of a head and then every place in a row. Empty without positions.</summary>
    public float[] Turns()
    {
        if (RotaryBase is not { } rotary) return [];
        var turns = new float[Size * Width];
        for (int i = 0; i < turns.Length / 2; i++)
        {
            double angle = i % Width * Math.Pow(rotary, -2.0 * (i / Width) / Size);
            (turns[2 * i], turns[2 * i + 1]) = ((float)Math.Cos(angle), (float)Math.Sin(angle));
        }
        return turns;
    }
}

/// <summary>Every head of an image times its gate. Parents: input, gate.</summary>
public sealed record GateHeadsOp(int Heads, int Channels, int Height, int Width) : TensorOp;

/// <summary>A loss: one number, the mean over all elements. Parents: prediction, targets, weights.</summary>
public abstract record LossOp : TensorOp;

/// <summary>Weighted binary cross-entropy on logits.</summary>
public sealed record BceWithLogitsOp : LossOp;

/// <summary>Weighted absolute difference.</summary>
public sealed record L1LossOp : LossOp;

/// <summary>Weighted squared difference.</summary>
public sealed record SquaredLossOp : LossOp;

/// <summary>The sum of losses, each times its factor. Parents: the losses.</summary>
public sealed record LossSumOp(IReadOnlyList<float> Factors) : TensorOp;

/// <summary>The sizes and settings of a transposed 2-D convolution, each per direction (H = rows, W = columns).</summary>
public readonly record struct ConvTranspose2DShape(int InC, int InH, int InW, int OutC, int KH, int KW, int StrideH = 1, int StrideW = 1, int PadH = 0, int PadW = 0)
{
    public int OutH => (InH - 1) * StrideH - 2 * PadH + KH;
    public int OutW => (InW - 1) * StrideW - 2 * PadW + KW;

    /// <summary>The convolution that goes the other way, from the large image to the small one, and of which this is the input gradient.</summary>
    public Conv2DShape Mirror => new(OutC, OutH, OutW, InC, KH, KW, StrideH, StrideW, PadH, PadW);

    internal void Validate()
    {
        if (InH < 1 || InW < 1 || OutH < 1 || OutW < 1) throw new ArgumentException($"ConvTranspose2D needs positive sizes, got {this}.");
        Mirror.Validate("ConvTranspose2D");
    }
}

/// <summary>The sizes and settings of a 2-D convolution, each per direction (H = rows, W = columns).</summary>
public readonly record struct Conv2DShape(int InC, int InH, int InW, int OutC, int KH, int KW,
    int StrideH = 1, int StrideW = 1, int PadH = 0, int PadW = 0, int DilationH = 1, int DilationW = 1)
{
    public int OutH => (InH + 2 * PadH - DilationH * (KH - 1) - 1) / StrideH + 1;
    public int OutW => (InW + 2 * PadW - DilationW * (KW - 1) - 1) / StrideW + 1;

    /// <summary>One pixel in, one pixel out: nothing to gather.</summary>
    public bool IsPointwise => KH == 1 && KW == 1 && StrideH == 1 && StrideW == 1 && PadH == 0 && PadW == 0;

    internal void Validate(string name)
    {
        if (InC < 1 || InH < 1 || InW < 1 || OutC < 1 || KH < 1 || KW < 1)
            throw new ArgumentException($"{name} needs positive sizes, got {this}.");
        if (StrideH < 1 || StrideW < 1 || PadH < 0 || PadW < 0 || DilationH < 1 || DilationW < 1)
            throw new ArgumentException($"{name} needs stride ≥ 1, pad ≥ 0 and dilation ≥ 1, got {this}.");
        // Before dividing: C# rounds towards zero, so a filter larger than the image could still seem to give one row.
        if (InH + 2 * PadH < DilationH * (KH - 1) + 1 || InW + 2 * PadW < DilationW * (KW - 1) + 1)
            throw new ArgumentException($"{name} output size is non-positive; check kernel/stride/pad: {this}.");
    }
}
