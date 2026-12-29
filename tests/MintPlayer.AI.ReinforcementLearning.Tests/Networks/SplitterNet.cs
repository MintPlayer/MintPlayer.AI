using MintPlayer.AI.ReinforcementLearning.Core.Nn;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Onnx;
using MintPlayer.AI.ReinforcementLearning.Core.Random;

namespace MintPlayer.AI.ReinforcementLearning.Tests.Networks;

/// <summary>The sizes of a <see cref="SplitterNet"/>.</summary>
/// <param name="Channels">Of the first level; each level below has twice as many, and half the height and width.</param>
/// <param name="Neck">What is left of the width in the middle of the layers that connect all columns.</param>
public sealed record SplitterNetShape(int Channels = 4, int Levels = 1, int Height = 8, int Width = 8, int Parts = 2, int Neck = 3, int Groups = 2)
{
    /// <summary>What the network reads: loudness, left and right.</summary>
    public const int Picture = 2;
    /// <summary>What is masked: real left, real right, imaginary left, imaginary right.</summary>
    public const int Mix = 4;

    public int Pixels => Height * Width;
}

/// <summary>
/// A U-Net that divides a mix into parts, with every operation of PLAN M77 in it. It is the example that they are tested and
/// measured with together, not the network of Mintbeats. For each spot of the mix it gives the share of each part, for left
/// and right, and multiplies the mix with it.
/// </summary>
public sealed class SplitterNet
{
    private readonly List<(string Name, IModule Layer)> _layers = [];
    private readonly Func<Tensor, Tensor>[] _in, _down, _up, _out;
    private readonly Func<Tensor, Tensor> _middle, _gate;
    private readonly IModule[] _parts;

    public SplitterNet(SplitterNetShape shape, Xoshiro256StarStar rng)
    {
        Shape = shape;
        int levels = shape.Levels;
        if (shape.Height % (1 << levels) != 0 || shape.Width % (1 << levels) != 0) throw new ArgumentException($"{shape.Height} x {shape.Width} cannot be halved {levels} times.");
        (_in, _down, _up, _out) = (new Func<Tensor, Tensor>[levels], new Func<Tensor, Tensor>[levels], new Func<Tensor, Tensor>[levels], new Func<Tensor, Tensor>[levels]);
        int channels = SplitterNetShape.Picture, h = shape.Height, w = shape.Width;
        for (int i = 0; i < levels; i++)
        {
            int c = shape.Channels << i;
            _in[i] = Block($"in{i}", new Conv2DLayer(new(channels, h, w, c, 3, 3, PadH: 1, PadW: 1), rng), c);
            _down[i] = Block($"down{i}", new Conv2DLayer(new(c, h, w, 2 * c, 2, 2, 2, 2), rng), 2 * c);
            (channels, h, w) = (2 * c, h / 2, w / 2);
        }
        var narrow = Layer("narrow", new WidthLinearLayer(channels, h, w, shape.Neck, rng));
        var wide = Block("wide", new WidthLinearLayer(channels, h, shape.Neck, w, rng), channels);
        _middle = x => x.Add(wide(narrow.Forward(x).Relu()));
        for (int i = levels - 1; i >= 0; i--)
        {
            int c = shape.Channels << i;
            _up[i] = Block($"up{i}", new ConvTranspose2DLayer(new(2 * c, h, w, c, 2, 2, 2, 2), rng), c);
            (h, w) = (2 * h, 2 * w);
            _out[i] = Block($"out{i}", new Conv2DLayer(new(2 * c, h, w, c, 3, 3, PadH: 1, PadW: 1), rng), c);
        }
        var tone = Layer("tone", new Conv1x1Layer(shape.Channels, shape.Channels, h, w, rng));
        var gate = Layer("gate", new Conv1x1Layer(shape.Channels, shape.Channels, h, w, rng));
        _gate = x => tone.Forward(x).Tanh().Mul(gate.Forward(x).Sigmoid());
        _parts = [.. Enumerable.Range(0, shape.Parts).Select(p => Layer($"part{p}", new Conv1x1Layer(shape.Channels, 2, h, w, rng)))];
    }

    public SplitterNetShape Shape { get; }

    /// <summary>Each part, as large as the mix.</summary>
    public Tensor[] Forward(Tensor picture, Tensor mix)
    {
        var skips = new Tensor[Shape.Levels];
        var y = picture;
        for (int i = 0; i < Shape.Levels; i++) y = _down[i](skips[i] = _in[i](y));
        y = _middle(y);
        for (int i = Shape.Levels - 1; i >= 0; i--)
        {
            int c = Shape.Channels << i;
            y = _out[i](_up[i](y).ConcatChannels(skips[i], c, c, Shape.Height >> i, Shape.Width >> i));
        }
        y = _gate(y);
        return [.. _parts.Select(part =>
        {
            // A share counts for the real and the imaginary number of its spot.
            var share = part.Forward(y).Sigmoid();
            return share.ConcatChannels(share, 2, 2, Shape.Height, Shape.Width).Mul(mix);
        })];
    }

    public IEnumerable<(string Name, Tensor Tensor)> NamedParameters()
        => _layers.SelectMany(l => l.Layer.Parameters().Zip(["weight", "bias"], (tensor, name) => ($"{l.Name}.{name}", tensor)));

    public IEnumerable<Tensor> Parameters() => NamedParameters().Select(p => p.Tensor);

    /// <summary>
    /// The network and its loss with a batch of one: the error of each part, and half of that of their sum. The inputs are the
    /// picture, the mix, each true part, their sum, and the weight of each number.
    /// </summary>
    public (Tensor Loss, Tensor[] Inputs) Record()
    {
        Tensor[] inputs = [Tensor.Zeros(1, SplitterNetShape.Picture * Shape.Pixels), .. Enumerable.Range(0, Shape.Parts + 3).Select(_ => Tensor.Zeros(1, SplitterNetShape.Mix * Shape.Pixels))];
        return (Loss(inputs), inputs);
    }

    public Tensor Loss(Tensor[] inputs)
    {
        var parts = Forward(inputs[0], inputs[1]);
        var weights = inputs[^1];
        return Tensor.SumLosses([.. parts.Select((part, p) => (part.L1Loss(inputs[2 + p], weights), 1f)), (parts.Aggregate((a, b) => a.Add(b)).SquaredLoss(inputs[^2], weights), 0.5f)]);
    }

    /// <summary>The network as it is used: picture and mix in, and all parts behind each other out.</summary>
    public (Tensor Output, Tensor[] Inputs) RecordUse()
    {
        Tensor[] inputs = [Tensor.Zeros(1, SplitterNetShape.Picture * Shape.Pixels), Tensor.Zeros(1, SplitterNetShape.Mix * Shape.Pixels)];
        return (Together(Forward(inputs[0], inputs[1])), inputs);
    }

    public Tensor Together(Tensor[] parts)
    {
        var all = parts[0];
        for (int p = 1; p < parts.Length; p++) all = all.ConcatChannels(parts[p], p * SplitterNetShape.Mix, SplitterNetShape.Mix, Shape.Height, Shape.Width);
        return all;
    }

    public OnnxNetwork Onnx()
    {
        var (output, inputs) = RecordUse();
        return new(output, [("picture", inputs[0], [SplitterNetShape.Picture, Shape.Height, Shape.Width]), ("mix", inputs[1], [SplitterNetShape.Mix, Shape.Height, Shape.Width])], NamedParameters());
    }

    private T Layer<T>(string name, T layer) where T : IModule
    {
        _layers.Add((name, layer));
        return layer;
    }

    private Func<Tensor, Tensor> Block(string name, IModule layer, int channels)
    {
        Layer(name, layer);
        var norm = Layer(name + "n", new GroupNorm(Shape.Groups, channels));
        return x => norm.Forward(layer.Forward(x)).Relu();
    }
}
