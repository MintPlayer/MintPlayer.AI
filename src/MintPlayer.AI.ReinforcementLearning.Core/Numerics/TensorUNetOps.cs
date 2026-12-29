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
}
