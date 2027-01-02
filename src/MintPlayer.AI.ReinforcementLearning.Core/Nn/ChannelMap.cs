namespace MintPlayer.AI.ReinforcementLearning.Core.Nn;

/// <summary>
/// Where each channel of a larger layer comes from in the smaller one, for <see cref="Net2Net"/>. A channel that is there
/// several times is the same number several times, so whoever adds channels up takes a part of each copy.
/// </summary>
public sealed class ChannelMap
{
    private readonly int[] _sources;
    private readonly bool[] _copies;
    private readonly int[] _times;

    private ChannelMap(int from, int[] sources, bool[] copies)
    {
        (From, _sources, _copies, _times) = (from, sources, copies, new int[from]);
        foreach (int source in sources) _times[source]++;
    }

    /// <summary>Channels of the smaller layer.</summary>
    public int From { get; }
    /// <summary>Channels of the larger layer.</summary>
    public int To => _sources.Length;

    /// <summary>The channel of the smaller layer that channel <paramref name="channel"/> of the larger one has.</summary>
    public int Source(int channel) => _sources[channel];
    /// <summary>Whether the larger layer has that channel already at an earlier place.</summary>
    public bool IsCopy(int channel) => _copies[channel];
    /// <summary>How often the larger layer has a channel of the smaller one.</summary>
    public int Times(int source) => _times[source];

    /// <summary>Nothing grows, such as what goes into the first layer and what comes out of the last.</summary>
    public static ChannelMap Same(int channels) => Widen(channels, channels);

    /// <summary>
    /// The channels there were, and behind them copies, from the first on and round again. With <paramref name="group"/>, whole groups of so
    /// many neighbours are copied: the size of the groups of a <see cref="GroupNorm"/>, or the numbers of one head of an attention.
    /// </summary>
    public static ChannelMap Widen(int from, int to, int group = 1)
    {
        if (group < 1 || from < 1 || to < from || from % group != 0 || to % group != 0) throw new ArgumentException($"{from} channels cannot grow to {to} in whole groups of {group}.");
        return new(from, [.. Enumerable.Range(0, to).Select(c => c / group % (from / group) * group + c % group)], [.. Enumerable.Range(0, to).Select(c => c >= from)]);
    }

    /// <summary>What <see cref="Numerics.Tensor.ConcatChannels"/> makes of two layers that grew.</summary>
    public static ChannelMap Concat(ChannelMap first, ChannelMap second)
        => new(first.From + second.From, [.. first._sources, .. second._sources.Select(s => s + first.From)], [.. first._copies, .. second._copies]);

    internal bool SameAs(ChannelMap other) => From == other.From && _sources.AsSpan().SequenceEqual(other._sources);

    /// <summary>Whether every block of <paramref name="size"/> channels is one of the blocks that there were.</summary>
    internal bool KeepsGroups(int size) => From % size == 0 && To % size == 0
        && Enumerable.Range(0, To).All(c => c % size == 0 ? _sources[c] % size == 0 : _sources[c] == _sources[c - 1] + 1);

    /// <summary>Whether every channel is there equally often.</summary>
    internal bool IsEven => _times.All(t => t == _times[0]);
}
