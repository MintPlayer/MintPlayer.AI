using MintPlayer.AI.ReinforcementLearning.Core.Nn;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Random;

namespace MintPlayer.AI.ReinforcementLearning.Tests.Networks;

/// <summary>The sizes of an <see cref="AttentionNet"/>.</summary>
/// <param name="In">The numbers of each band in one moment.</param>
/// <param name="Out">What the network answers for each band.</param>
/// <param name="Channels">What a band becomes.</param>
/// <param name="HeadSize">Numbers of one head; the heads together need not be as many as the channels.</param>
/// <param name="Wide">How many times as many channels the middle of a feed-forward layer has, and that of the last layers.</param>
public sealed record AttentionNetShape(int[] In, int[] Out, int Channels, int Heads, int HeadSize, int Moments, int Blocks, int Wide = 4)
{
    public static AttentionNetShape Small(int heads, int headSize) => new([2, 5, 3], [3, 6, 4], 4, heads, headSize, 6, 2);

    /// <summary>The network of rule 4 in D4 of docs/prd/BANDS_ATTENTION_GROWTH_PRD.md, with the 62 bands of the published BS-RoFormer: 8 to 516 numbers.</summary>
    public static AttentionNetShape Large(int blocks = 5)
    {
        int[] bands = [.. new[] { (2, 24), (4, 12), (12, 8), (24, 8), (48, 8), (128, 1), (129, 1) }.SelectMany(b => Enumerable.Repeat(4 * b.Item1, b.Item2))];
        return new(bands, bands, 128, 4, 32, 517, blocks);
    }

    public int Bands => In.Length;
}

/// <summary>
/// A network in the shape of the published BS-RoFormer: every band is normalized and becomes a row of channels; then in turn attention along the
/// time and along the bands, each with positions, a gate for every head and a feed-forward layer; and a small network for every band at the
/// end, with a gated last layer. It is the example with which the operations of PLAN M78 are tested together.
/// </summary>
public sealed class AttentionNet : BandNet
{
    private readonly BandRmsNorm _first;
    private readonly BandLinearLayer _split, _hidden, _values, _gates;
    private readonly Func<Tensor, Tensor>[] _blocks;
    private readonly RmsNorm _last;

    public AttentionNet(AttentionNetShape shape, Xoshiro256StarStar rng) : base(shape.Moments, shape.In, shape.Out)
    {
        Shape = shape;
        var (d, b, t) = (shape.Channels, shape.Bands, shape.Moments);
        int[] each = [.. Enumerable.Repeat(d, b)], wide = [.. Enumerable.Repeat(shape.Wide * d, b)];
        _first = Layer("first", new BandRmsNorm(1, t, shape.In));
        _split = Layer("split", new BandLinearLayer(1, t, shape.In, each, rng));
        _blocks = [.. Enumerable.Range(0, shape.Blocks).SelectMany(i => new[] { Block($"time{i}", b, t, rng), Turned(Block($"bands{i}", t, b, rng)) })];
        _last = Layer("last", new RmsNorm(d, b, t));
        _hidden = Layer("hidden", new BandLinearLayer(1, t, each, wide, rng));
        _values = Layer("values", new BandLinearLayer(1, t, wide, shape.Out, rng));
        _gates = Layer("gates", new BandLinearLayer(1, t, wide, shape.Out, rng));

        Func<Tensor, Tensor> Turned(Func<Tensor, Tensor> block) => x => block(x.Permute([d, b, t], [0, 2, 1])).Permute([d, t, b], [0, 2, 1]);
    }

    public AttentionNetShape Shape { get; }

    public override Tensor Forward(Tensor sound)
    {
        var (d, b, t) = (Shape.Channels, Shape.Bands, Shape.Moments);
        var y = _split.Forward(_first.Forward(sound)).Permute([t, b, d], [2, 1, 0]);
        foreach (var block in _blocks) y = block(y);
        y = _hidden.Forward(_last.Forward(y).Permute([d, b, t], [2, 1, 0])).Tanh();
        return _values.Forward(y).Mul(_gates.Forward(y).Sigmoid());
    }

    private Func<Tensor, Tensor> Block(string name, int height, int width, Xoshiro256StarStar rng)
    {
        int d = Shape.Channels, all = Shape.Heads * Shape.HeadSize, wide = Shape.Wide * d;
        Conv1x1Layer Mix(string part, int from, int to, bool bias) => Layer($"{name}_{part}", new Conv1x1Layer(from, to, height, width, rng, bias));
        var norm = Layer($"{name}_norm", new RmsNorm(d, height, width));
        Conv1x1Layer q = Mix("q", d, all, false), k = Mix("k", d, all, false), v = Mix("v", d, all, false), gate = Mix("gate", d, Shape.Heads, true), back = Mix("back", all, d, false);
        var second = Layer($"{name}_second", new RmsNorm(d, height, width));
        Conv1x1Layer widen = Mix("widen", d, wide, true), narrow = Mix("narrow", wide, d, true);
        return x =>
        {
            var y = norm.Forward(x);
            var taken = q.Forward(y).Attention(k.Forward(y), v.Forward(y), Shape.Heads, all, height, width, rotaryBase: 10_000f);
            x = x.Add(back.Forward(taken.GateHeads(gate.Forward(y).Sigmoid(), Shape.Heads, all, height, width)));
            return x.Add(narrow.Forward(widen.Forward(second.Forward(x)).Gelu()));
        };
    }
}
