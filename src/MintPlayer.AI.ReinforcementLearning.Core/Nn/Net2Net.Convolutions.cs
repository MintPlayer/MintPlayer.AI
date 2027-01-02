using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Random;

namespace MintPlayer.AI.ReinforcementLearning.Core.Nn;

// Growing for networks of convolutions; the summary of the class is in Net2Net.cs.
public static partial class Net2Net
{
    /// <summary>A <see cref="Conv2DLayer"/>, <see cref="Conv1x1Layer"/> or <see cref="DepthwiseConv2DLayer"/>.</summary>
    /// <param name="in">How the channels that go in grew. For a depthwise layer the same as <paramref name="out"/>.</param>
    public static void Widen(ConvLayer old, ConvLayer larger, ChannelMap @in, ChannelMap @out, float noise, Xoshiro256StarStar rng)
    {
        var (a, b) = (old.Shape, larger.Shape);
        if (old.GetType() != larger.GetType() || (a.KH, a.KW) != (b.KH, b.KW)) throw new ArgumentException($"A {old.GetType().Name} of {a.KH} x {a.KW} cannot fill a {larger.GetType().Name} of {b.KH} x {b.KW}.");
        if (old.HasBias != larger.HasBias) throw new ArgumentException("One of the two layers has a bias and the other has none.");
        Check(@in, a.InC, b.InC);
        Check(@out, a.OutC, b.OutC);
        int taps = a.KH * a.KW;
        if (old is DepthwiseConv2DLayer)
        {
            // A filter sees its own channel only, so nothing is added up and nothing divided.
            if (!@in.SameAs(@out)) throw new ArgumentException("The channels of a depthwise layer go in and come out in the same way.");
            Fill(old.Weight, larger.Weight, null, taps, @out, outsFirst: true, noise, rng);
        }
        else Fill(old.Weight, larger.Weight, @in, taps, @out, outsFirst: false, noise, rng);
        if (old.HasBias) Copy(old.Bias, larger.Bias, @out);
    }

    public static void Widen(ConvTranspose2DLayer old, ConvTranspose2DLayer larger, ChannelMap @in, ChannelMap @out, float noise, Xoshiro256StarStar rng)
    {
        var (a, b) = (old.Shape, larger.Shape);
        if ((a.KH, a.KW) != (b.KH, b.KW)) throw new ArgumentException($"A filter of {a.KH} x {a.KW} cannot fill one of {b.KH} x {b.KW}.");
        Check(@in, a.InC, b.InC);
        Check(@out, a.OutC, b.OutC);
        // Here the numbers of a filter belong to the channel that comes out.
        int taps = a.KH * a.KW, outs = b.OutC * taps;
        for (int o = 0; o < outs; o++)
            for (int i = 0; i < b.InC; i++)
            {
                int channel = o / taps, source = @in.Source(i);
                float value = old.Weight.Data[(@out.Source(channel) * taps + o % taps) * a.InC + source] / @in.Times(source);
                larger.Weight.Data[o * b.InC + i] = @out.IsCopy(channel) ? Noisy(value, noise, rng) : value;
            }
        Copy(old.Bias, larger.Bias, @out);
    }

    /// <summary>
    /// A group normalization stays the same only when whole groups are copied, so the groups keep their size and there are more of
    /// them. Behind a <see cref="Tensor.ConcatChannels"/>, no group may have channels of both sides.
    /// </summary>
    public static void Widen(GroupNorm old, GroupNorm larger, ChannelMap map)
    {
        Check(map, old.Gamma.Length, larger.Gamma.Length);
        int size = old.Gamma.Length / old.Groups;
        if (larger.Gamma.Length / larger.Groups != size || !map.KeepsGroups(size))
            throw new ArgumentException($"A GroupNorm with groups of {size} channels grows in whole groups of {size}: {larger.Groups} groups of {larger.Gamma.Length / larger.Groups}, or this map, do not.");
        Copy(old.Gamma, larger.Gamma, map);
        Copy(old.Beta, larger.Beta, map);
    }

    /// <summary>The running statistics grow with it.</summary>
    public static void Widen(BatchNorm2D old, BatchNorm2D larger, ChannelMap map)
    {
        Check(map, old.Gamma.Length, larger.Gamma.Length);
        foreach (var (from, to) in old.Parameters().Concat(old.Buffers()).Zip(larger.Parameters().Concat(larger.Buffers()))) Copy(from, to, map);
    }

    /// <summary>
    /// The size of a place is taken over all channels, so this stays the same only when every channel is there equally often: twice as
    /// wide, and not one and a half times.
    /// </summary>
    public static void Widen(RmsNorm old, RmsNorm larger, ChannelMap map)
    {
        Check(map, old.Gamma.Length, larger.Gamma.Length);
        if (!map.IsEven) throw new ArgumentException($"An RmsNorm of {map.From} channels does not stay the same with {map.To}: every channel has to be there equally often.");
        Copy(old.Gamma, larger.Gamma, map);
    }

    /// <summary>A layer of which nothing grows, such as one along the width, which has the same weights for every channel.</summary>
    public static void Copy(IModule old, IModule same)
    {
        Tensor[] from = All(old), to = All(same);
        if (!from.Select(t => t.Length).SequenceEqual(to.Select(t => t.Length))) throw new ArgumentException($"The two {old.GetType().Name}s have different sizes.");
        foreach (var (a, b) in from.Zip(to)) a.Data.CopyTo(b.Data, 0);

        static Tensor[] All(IModule module) => [.. module.Parameters(), .. module is IHasBuffers more ? more.Buffers() : []];
    }

    /// <summary>
    /// Makes a network deeper: for the last normalization of a new block whose outcome is added to what went in. The block then adds
    /// next to nothing in the beginning. Not exactly nothing: a ReLU behind it that gets only zeros passes no gradient on, and learns nothing.
    /// </summary>
    public static void Quiet(GroupNorm last, float factor = 0.01f) => Quiet(last.Gamma, last.Beta, factor);

    /// <inheritdoc cref="Quiet(GroupNorm, float)"/>
    public static void Quiet(BatchNorm2D last, float factor = 0.01f) => Quiet(last.Gamma, last.Beta, factor);

    private static void Quiet(Tensor gamma, Tensor beta, float factor)
    {
        Array.Fill(gamma.Data, factor);
        Array.Clear(beta.Data);
    }

    /// <param name="in">Null when the numbers that go in are not channels, and nothing is divided.</param>
    /// <param name="taps">Weights between one channel that goes in and one that comes out.</param>
    private static void Fill(Tensor old, Tensor larger, ChannelMap? @in, int taps, ChannelMap @out, bool outsFirst, float noise, Xoshiro256StarStar rng)
    {
        int ins = (@in?.To ?? 1) * taps, oldIns = (@in?.From ?? 1) * taps;
        for (int o = 0; o < @out.To; o++)
            for (int i = 0; i < ins; i++)
            {
                int channel = i / taps, source = @in?.Source(channel) ?? 0, from = source * taps + i % taps, to = @out.Source(o);
                float value = old.Data[outsFirst ? to * oldIns + from : from * @out.From + to] / (@in?.Times(source) ?? 1);
                larger.Data[outsFirst ? o * ins + i : i * @out.To + o] = @out.IsCopy(o) ? Noisy(value, noise, rng) : value;
            }
    }

    private static float Noisy(float value, float noise, Xoshiro256StarStar rng) => value * (1 + noise * (float)(2 * rng.NextDouble() - 1));

    private static void Copy(Tensor old, Tensor larger, ChannelMap map)
    {
        for (int c = 0; c < map.To; c++) larger.Data[c] = old.Data[map.Source(c)];
    }

    private static void Check(ChannelMap map, int from, int to)
    {
        if (map.From != from || map.To != to) throw new ArgumentException($"The layers go from {from} channels to {to}, the map from {map.From} to {map.To}.");
    }
}
