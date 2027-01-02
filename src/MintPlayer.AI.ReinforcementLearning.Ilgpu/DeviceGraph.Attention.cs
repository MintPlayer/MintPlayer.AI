using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using static MintPlayer.AI.ReinforcementLearning.Ilgpu.IlgpuBackend;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace MintPlayer.AI.ReinforcementLearning.Ilgpu;

// Attention (PLAN M78.9), and what is made again on the way back instead of kept.
internal sealed partial class DeviceGraph<T>
{
    /// <summary>Numbers that never change, such as the turns of positions. They are put on the device with the memory.</summary>
    private readonly List<(Slot At, float[] Numbers)> _constants = [];
    private readonly Dictionary<(int Places, int Size, float Base), Slot> _turns = [];
    private readonly long _largestTable;
    private readonly bool _keepEverything;
    /// <summary>Results that are made again on the way back, and how often they are read there.</summary>
    private readonly Dictionary<Tensor, int> _again = new(ReferenceEqualityComparer.Instance);

    /// <summary>What the tables of attention take; part of <see cref="PeakBytes"/>.</summary>
    public long TableBytes { get; private set; }

    // ── made again ──

    /// <summary>These follow in one cheap step from what their own way back needs anyway.</summary>
    private bool IsMadeAgain(Tensor tensor) => !_keepEverything && tensor.Op is GeluOp or RmsNormOp or BandRmsNormOp or GateHeadsOp;

    /// <summary>
    /// A result for the way back. If it was not kept, it is made again here, from the same numbers and with the same kernel, so it is
    /// the same to the last bit.
    /// </summary>
    private Slot Kept(Tensor tensor)
    {
        var source = Source(tensor);
        if (_again.Remove(source, out int readers))
        {
            Make(source);
            _readers[source] = readers;
        }
        return _values[source];
    }

    private void Make(Tensor node)
    {
        switch (node.Op)
        {
            case GeluOp:
                Gelu(Kept(node.Parents[0]), _values[node] = Allocate(node));
                break;
            case RmsNormOp or BandRmsNormOp:
                TimesGamma(_normalized[node], Weight(node.Parents[1]), _values[node] = Allocate(node), LinesOf(node.Op).Inner);
                break;
            case GateHeadsOp gate:
                var (x, by) = (Kept(node.Parents[0]), Kept(node.Parents[1]));
                Gate(x, by, _values[node] = Allocate(node), gate);
                break;
        }
    }

    private void Gelu(Slot from, Slot to) => _steps.Add(() => _backend.GeluTo(Of(from), Of(to)));
    private void TimesGamma(Slot normalized, Func<V> gamma, Slot to, int inner) => _steps.Add(() => _backend.ScaleTo(Of(normalized), gamma(), Of(to), inner));
    private void Gate(Slot x, Slot gate, Slot to, GateHeadsOp op) => _steps.Add(() => _backend.GateTo(Of(x), Of(gate), Of(to), op.Channels / op.Heads, op.Height * op.Width));

    private void GateBackward(Tensor node, GateHeadsOp op, Slot d)
    {
        var (x, gate) = (node.Parents[0], node.Parents[1]);
        var (a, b) = (Kept(x), Kept(gate));
        int size = op.Channels / op.Heads, pixels = op.Height * op.Width;
        if (NeedsGradient(gate))
        {
            var dGate = Numbers(b.Length);
            _steps.Add(() => _backend.GateBackward(Of(a), Of(d), Of(dGate), size, pixels));
            Give(gate, dGate);
        }
        if (NeedsGradient(x)) _steps.Add(() => _backend.GateTo(Of(d), Of(b), Of(d), size, pixels));
        Done(x);
        Done(gate);
        Give(x, d);
    }

    // ── attention ──

    /// <summary>Before anything else gets a place, because these may never be written over.</summary>
    private void AllocateTurns(AttentionOp op)
    {
        if (op.RotaryBase is not { } rotary || _turns.ContainsKey((op.Width, op.Size, rotary))) return;
        float[] numbers = op.Turns();
        var at = _turns[(op.Width, op.Size, rotary)] = Allocate(numbers.Length);
        _constants.Add((at, numbers));
    }

    /// <summary>The pieces that are done one after the other, and the room that each needs: all rows of a head, or fewer if their tables are too large.</summary>
    private (HeadRows[] Pieces, long Table, long Numbers, Func<V?> Turns) Pieces(AttentionOp op)
    {
        long square = (long)op.Width * op.Width;
        int rows = (int)Math.Clamp(_largestTable / square, 1, op.Height), head = op.Size * op.Height * op.Width;
        HeadRows[] pieces = [.. from one in Enumerable.Range(0, _batch * op.Heads)
                                from row in Enumerable.Range(0, (op.Height + rows - 1) / rows)
                                let first = row * rows
                                select new HeadRows(one * head + first * op.Width, Math.Min(rows, op.Height - first), op.Size, op.Height, op.Width)];
        var turns = op.RotaryBase is { } rotary ? _turns[(op.Width, op.Size, rotary)] : null;
        return (pieces, rows * square, (long)rows * op.Size * op.Width, () => turns is null ? null : View(turns));
    }

    private void Attend(AttentionOp op, Slot q, Slot k, Slot v, Slot to)
    {
        var (pieces, tableSize, size, turns) = Pieces(op);
        Slot table = Allocate(tableSize), a = Allocate(size), b = Allocate(size);
        TableBytes = Math.Max(TableBytes, tableSize * sizeof(float));
        float scale = op.Scale;
        _steps.Add(() =>
        {
            foreach (var piece in pieces)
            {
                _backend.Lift(Of(q), View(a), turns(), piece);
                _backend.Lift(Of(k), View(b), turns(), piece);
                Scores(View(a), View(b), View(table), piece);
                _backend.Softmax(View(table), piece.Rows, piece.Width, scale);
                _backend.Lift(Of(v), View(b), null, piece);
                TakeByLine(View(b), View(table), View(a), piece);
                _backend.Lower(View(a), Of(to), null, piece);
            }
        });
        foreach (var slot in new[] { table, a, b }) Release(slot);
    }

    private void AttentionBackward(Tensor node, AttentionOp op, Slot d)
    {
        var (x, y, z) = (node.Parents[0], node.Parents[1], node.Parents[2]);
        var (q, k, v) = (Kept(x), Kept(y), Kept(z));
        Slot? dq = NeedsGradient(x) ? Allocate(node) : null, dk = NeedsGradient(y) ? Allocate(node) : null, dv = NeedsGradient(z) ? Allocate(node) : null;
        AttendBackward(op, q, k, v, d, dq, dk, dv);
        Release(d);
        foreach (var parent in node.Parents) Done(parent);
        foreach (var (parent, gradient) in new[] { (x, dq), (y, dk), (z, dv) })
            if (gradient is not null) Give(parent, gradient);
    }

    private void AttendBackward(AttentionOp op, Slot q, Slot k, Slot v, Slot d, Slot? dq, Slot? dk, Slot? dv)
    {
        var (pieces, tableSize, size, turns) = Pieces(op);
        Slot table = Allocate(tableSize), slopes = Allocate(tableSize), a = Allocate(size), b = Allocate(size), c = Allocate(size), e = Allocate(size);
        TableBytes = Math.Max(TableBytes, 2 * tableSize * sizeof(float));
        float scale = op.Scale;
        _steps.Add(() =>
        {
            foreach (var piece in pieces)
            {
                // The table was not kept, so it is made again.
                _backend.Lift(Of(q), View(a), turns(), piece);
                _backend.Lift(Of(k), View(b), turns(), piece);
                Scores(View(a), View(b), View(table), piece);
                _backend.Softmax(View(table), piece.Rows, piece.Width, scale);

                _backend.Lift(Of(v), View(c), null, piece);
                _backend.Lift(Of(d), View(e), null, piece);
                Scores(View(e), View(c), View(slopes), piece);
                if (dv is not null)
                {
                    TakeByColumn(View(e), View(table), View(c), piece);
                    _backend.Lower(View(c), Of(dv), null, piece);
                }
                _backend.SoftmaxBackward(View(table), View(slopes), piece.Rows, piece.Width, scale);
                if (dq is not null)
                {
                    TakeByLine(View(b), View(slopes), View(c), piece);
                    _backend.Lower(View(c), Of(dq), turns(), piece);
                }
                if (dk is not null)
                {
                    TakeByColumn(View(a), View(slopes), View(c), piece);
                    _backend.Lower(View(c), Of(dk), turns(), piece);
                }
            }
        });
        foreach (var slot in new[] { table, slopes, a, b, c, e }) Release(slot);
    }

    // The three products of attention. A table has a line for each place that asks, with a number for each place that answers.

    /// <summary>table[i, j] = Σ over the numbers of a head of q[i] · k[j].</summary>
    private void Scores(V q, V k, V table, HeadRows p)
    {
        int w = p.Width, one = p.Size * w;
        if (_nvidia is not null) _nvidia.Product((Plain(k), false, w, one), (Plain(q), true, w, one), (Plain(table), w, (long)w * w), w, w, p.Size, p.Rows);
        else _backend.Product(Plain(q), Plain(k), q, Plain(table), new StridedLayout(w, w, p.Size, 1, w, one, w, 1, one, w * w, bias: false), p.Rows);
    }

    /// <summary>y[i] = Σ over j of table[i, j] · v[j].</summary>
    private void TakeByLine(V v, V table, V y, HeadRows p)
    {
        int w = p.Width, one = p.Size * w;
        if (_nvidia is not null) _nvidia.Product((Plain(table), true, w, (long)w * w), (Plain(v), false, w, one), (Plain(y), w, one), w, p.Size, w, p.Rows);
        else _backend.Product(Plain(v), Plain(table), v, Plain(y), new StridedLayout(p.Size, w, w, w, 1, one, 1, w, w * w, one, bias: false), p.Rows);
    }

    /// <summary>y[j] = Σ over i of table[i, j] · v[i].</summary>
    private void TakeByColumn(V v, V table, V y, HeadRows p)
    {
        int w = p.Width, one = p.Size * w;
        if (_nvidia is not null) _nvidia.Product((Plain(table), false, w, (long)w * w), (Plain(v), false, w, one), (Plain(y), w, one), w, p.Size, w, p.Rows);
        else _backend.Product(Plain(v), Plain(table), v, Plain(y), new StridedLayout(p.Size, w, w, w, 1, one, w, 1, w * w, one, bias: false), p.Rows);
    }
}
