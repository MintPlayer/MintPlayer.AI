using MintPlayer.AI.ReinforcementLearning.Core.Nn;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Onnx;
using MintPlayer.AI.ReinforcementLearning.Core.Random;

namespace MintPlayer.AI.ReinforcementLearning.Tests.Networks;

/// <summary>The sizes of a <see cref="MixerNet"/>.</summary>
/// <param name="In">The numbers of each band in one moment.</param>
/// <param name="Out">What the network answers for each band.</param>
/// <param name="Channels">What a band becomes.</param>
public sealed record MixerNetShape(int[] In, int[] Out, int Channels = 4, int Moments = 6, int Blocks = 2)
{
    public static readonly MixerNetShape Small = new([2, 5, 3], [3, 6, 4]);

    public int Bands => In.Length;
    public int InputSize => Moments * In.Sum();
    public int OutputSize => Moments * Out.Sum();
}

/// <summary>
/// A network that divides a sound into bands and has only convolutions: gated layers with growing steps along the time, and a
/// table over the bands. It is the example with which the operations of PLAN M78.1 to M78.3 are tested together, not the network of Mintbeats.
/// </summary>
public sealed class MixerNet
{
    private readonly List<(string Name, IModule Layer)> _layers = [];
    private readonly BandLinearLayer _split, _join;
    private readonly (Conv2DLayer Time, WidthLinearLayer Bands)[] _blocks;

    public MixerNet(MixerNetShape shape, Xoshiro256StarStar rng)
    {
        Shape = shape;
        var (d, b, t) = (shape.Channels, shape.Bands, shape.Moments);
        int[] each = [.. Enumerable.Repeat(d, b)];
        _split = Layer("split", new BandLinearLayer(1, t, shape.In, each, rng));
        _blocks = [.. Enumerable.Range(0, shape.Blocks).Select(i => (
            Layer($"time{i}", new Conv2DLayer(new(d, b, t, 2 * d, 1, 3, PadW: 1 << i, DilationW: 1 << i), rng)),
            Layer($"bands{i}", new WidthLinearLayer(d, t, b, b, rng))))];
        _join = Layer("join", new BandLinearLayer(1, t, each, shape.Out, rng));
    }

    public MixerNetShape Shape { get; }

    public Tensor Forward(Tensor sound)
    {
        var (d, b, t) = (Shape.Channels, Shape.Bands, Shape.Moments);
        var y = _split.Forward(sound).Reshape(sound.Rows, t * b, d).Reshape(sound.Rows, t * b * d).Permute([t, b, d], [2, 1, 0]);
        foreach (var (time, bands) in _blocks)
        {
            var both = time.Forward(y);
            y = y.Add(both.SliceChannels(0, d, 2 * d, b, t).Mul(both.SliceChannels(d, d, 2 * d, b, t).Sigmoid()));
            y = y.Add(bands.Forward(y.Permute([d, b, t], [0, 2, 1])).Permute([d, t, b], [0, 2, 1]));
        }
        return _join.Forward(y.Permute([d, b, t], [2, 1, 0]));
    }

    public IEnumerable<(string Name, Tensor Tensor)> NamedParameters()
        => _layers.SelectMany(l => l.Layer.Parameters().Zip(["weight", "bias"], (tensor, name) => ($"{l.Name}.{name}", tensor)));

    public IEnumerable<Tensor> Parameters() => NamedParameters().Select(p => p.Tensor);

    /// <summary>The network and its loss with a batch of one. The inputs are the sound, the right answer, and the weight of each number.</summary>
    public (Tensor Loss, Tensor Output, Tensor[] Inputs) Record()
    {
        Tensor[] inputs = [Tensor.Zeros(1, Shape.InputSize), Tensor.Zeros(1, Shape.OutputSize), Tensor.Zeros(1, Shape.OutputSize)];
        var output = Forward(inputs[0]);
        return (output.L1Loss(inputs[1], inputs[2]), output, inputs);
    }

    public OnnxNetwork Onnx()
    {
        var (_, output, inputs) = Record();
        return new(output, inputs[0], [1, Shape.Moments, Shape.In.Sum()], NamedParameters());
    }

    private T Layer<T>(string name, T layer) where T : IModule
    {
        _layers.Add((name, layer));
        return layer;
    }
}
