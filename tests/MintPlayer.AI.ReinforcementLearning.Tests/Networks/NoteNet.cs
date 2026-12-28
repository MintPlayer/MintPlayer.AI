using MintPlayer.AI.ReinforcementLearning.Core.Nn;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Random;

namespace MintPlayer.AI.ReinforcementLearning.Tests.Networks;

/// <summary>The sizes of a <see cref="NoteNet"/>. The defaults are the network of the first trial (PRD M76, section 2).</summary>
/// <param name="Frames">Moments in one window of sound.</param>
/// <param name="Bins">Tones that go in, three for each key.</param>
/// <param name="Wide">Widths of the filters along the keys, taken in turn.</param>
public sealed record NoteNetShape(int Channels = 80, int First = 24, int Depth = 8, int Frames = 172, int Bins = 264, int Wide1 = 25, int Wide2 = 49)
{
    /// <summary>The same tone and its harmonics, on top of each other.</summary>
    public const int Harmonics = 8;
    /// <summary>All instruments together, and each family.</summary>
    public const int Voices = 7;
    /// <summary>Beginnings of all voices, then what sounds.</summary>
    public const int Outputs = 2 * Voices;

    public int Keys => Bins / 3;
    public int InputSize => Harmonics * Frames * Bins;
    public int OutputSize => Outputs * Frames * Keys;
}

/// <summary>
/// Hears notes: [N, 8·frames·bins] → logits [N, 14·frames·keys]. The network that the convolutions, the device trainer and
/// ONNX are tested with, layer by layer as in its PyTorch script, with the same names, so that weights go both ways. It
/// began as the network of Mintbeats, which has its own copy, and training, in MintPlayer.Spark (libs/music/note-hearing).
/// </summary>
public sealed class NoteNet : IModule, IHasBuffers
{
    private readonly List<(string Name, ConvLayer Layer)> _convs = [];
    private readonly List<(string Name, BatchNorm2D Layer)> _norms = [];
    private readonly BatchNorm2D _norm, _firstNorm;
    private readonly ConvLayer _first, _keys, _out;
    private readonly Block[] _blocks;
    private readonly Tensor _place;

    public NoteNet(NoteNetShape shape, Xoshiro256StarStar rng)
    {
        if (shape.Bins % 3 != 0) throw new ArgumentException("A network needs three tones for each key.");
        Shape = shape;
        var (c, frames, keys) = (shape.Channels, shape.Frames, shape.Keys);
        _norm = Norm("norm", NoteNetShape.Harmonics);
        _first = Conv("first", new Conv2DLayer(new(NoteNetShape.Harmonics, frames, shape.Bins, shape.First, 3, 5, PadH: 1, PadW: 2), rng));
        _firstNorm = Norm("fn", shape.First);
        _keys = Conv("keys", new Conv2DLayer(new(shape.First, frames, shape.Bins, c, 3, 9, StrideW: 3, PadH: 1, PadW: 3), rng));
        _place = new Tensor(new float[c * keys], c, keys) { RequiresGrad = true };
        _blocks = Enumerable.Range(0, shape.Depth).Select(i =>
        {
            int gap = 1 << (i % 4), wide = i % 2 == 0 ? shape.Wide1 : shape.Wide2;
            return new Block(
                Conv($"blocks.{i}.a", new DepthwiseConv2DLayer(new(c, frames, keys, c, 5, 5, PadH: 2 * gap, PadW: 2, DilationH: gap), rng)),
                Conv($"blocks.{i}.b", new DepthwiseConv2DLayer(new(c, frames, keys, c, 1, wide, PadW: wide / 2), rng)),
                Norm($"blocks.{i}.n", c),
                Conv($"blocks.{i}.up", new Conv1x1Layer(c, 2 * c, frames, keys, rng)),
                Conv($"blocks.{i}.down", new Conv1x1Layer(2 * c, c, frames, keys, rng)));
        }).ToArray();
        _out = Conv("out", new Conv1x1Layer(c, NoteNetShape.Outputs, frames, keys, rng));
        Array.Fill(_out.Bias.Data, -4f); // nearly nothing sounds: start from there
    }

    public NoteNetShape Shape { get; }

    /// <summary>True while it learns; false to use it, with the statistics that it gathered.</summary>
    public bool Training
    {
        get => _norm.Training;
        set
        {
            foreach (var (_, norm) in _norms) norm.Training = value;
        }
    }

    public Tensor Forward(Tensor input)
    {
        var y = _firstNorm.Forward(_first.Forward(_norm.Forward(input))).Relu();
        y = _keys.Forward(y).AddChannelOffset(_place, Shape.Channels, Shape.Frames, Shape.Keys);
        foreach (var block in _blocks) y = block.Forward(y);
        return _out.Forward(y.Relu());
    }

    /// <summary>Everything that training changes by its gradient, by its name in the PyTorch script.</summary>
    public IEnumerable<(string Name, Tensor Tensor)> NamedParameters()
    {
        yield return ("place", _place);
        foreach (var (name, conv) in _convs)
        {
            yield return (name + ".weight", conv.Weight);
            yield return (name + ".bias", conv.Bias);
        }
        foreach (var (name, norm) in _norms)
        {
            yield return (name + ".weight", norm.Gamma);
            yield return (name + ".bias", norm.Beta);
        }
    }

    /// <summary>The statistics of the normalizations, by their names in the PyTorch script.</summary>
    public IEnumerable<(string Name, Tensor Tensor)> NamedBuffers()
    {
        foreach (var (name, norm) in _norms)
        {
            yield return (name + ".running_mean", norm.RunningMean);
            yield return (name + ".running_var", norm.RunningVariance);
        }
    }

    public IEnumerable<Tensor> Parameters() => NamedParameters().Select(p => p.Tensor);
    public IEnumerable<Tensor> Buffers() => NamedBuffers().Select(b => b.Tensor);

    private ConvLayer Conv(string name, ConvLayer layer)
    {
        _convs.Add((name, layer));
        return layer;
    }

    private BatchNorm2D Norm(string name, int channels)
    {
        var layer = new BatchNorm2D(channels);
        _norms.Add((name, layer));
        return layer;
    }

    /// <summary>Listens along time (with gaps) and along the keys, mixes the channels, and adds the outcome to what came in.</summary>
    private sealed record Block(ConvLayer Time, ConvLayer Pitch, BatchNorm2D Norm, ConvLayer Up, ConvLayer Down)
    {
        public Tensor Forward(Tensor x)
            => x.Add(Down.Forward(Up.Forward(Norm.Forward(Time.Forward(x).Add(Pitch.Forward(x)))).Relu()));
    }
}
