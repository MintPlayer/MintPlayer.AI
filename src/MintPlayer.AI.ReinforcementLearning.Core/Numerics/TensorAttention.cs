using System.Numerics.Tensors;

namespace MintPlayer.AI.ReinforcementLearning.Core.Numerics;

// Attention and what goes with it (PLAN M78.9, issue #92). Images are [N, C·H·W].
public sealed partial class Tensor
{
    /// <summary>
    /// Attention along the width of an image, each row apart (PyTorch's <c>scaled_dot_product_attention</c>): every place asks (this) and takes
    /// from the <paramref name="values"/> of all places in its row, the most from those whose <paramref name="keys"/> fit its question.
    /// All three are [N, C·H·W], and so is the result. The numbers of a head are neighbours among the channels: <c>channels / heads</c> each.
    /// To go along another axis, use <see cref="Permute"/> before and after.
    /// </summary>
    /// <param name="rotaryBase">
    /// Null for no positions. Otherwise (usually 10,000) questions and keys are turned by their place in the row, counted from 0: the numbers 2i and
    /// 2i + 1 of a head of d numbers, as a pair, by <c>place · base^(−2i/d)</c>. Some networks pair the first half with the second instead; their weights do not fit here.
    /// </param>
    public Tensor Attention(Tensor keys, Tensor values, int heads, int channels, int height, int width, float? rotaryBase = null)
    {
        foreach (var t in new[] { this, keys, values }) CheckRank2(t);
        if (channels < 1 || height < 1 || width < 1 || new[] { this, keys, values }.Any(t => t.Rows != Rows || t.Cols != channels * height * width))
            throw new ArgumentException($"Attention: [{Rows}, {Cols}], [{keys.Rows}, {keys.Cols}] and [{values.Rows}, {values.Cols}] are not all images of {channels} channels of {height} x {width}.");
        if (heads < 1 || channels % heads != 0) throw new ArgumentException($"Attention: {channels} channels do not divide into {heads} heads.");
        int size = channels / heads, pixels = height * width;
        if (rotaryBase is { } b && (!(b > 0) || size % 2 != 0)) throw new ArgumentException($"Attention: positions need a base above 0 and an even number of numbers in a head, got {b} and {size}.");

        var op = new AttentionOp(heads, channels, height, width, rotaryBase);
        if (WithoutNumbers(Shape, [this, keys, values], op) is { } recorded) return recorded;
        float[] turns = op.Turns(), questions = Data, k = keys.Data, v = values.Data;
        int lines = Rows * heads * height;
        double scale = 1 / Math.Sqrt(size);
        var data = new float[Length];
        Parallel.For(0, lines, line =>
        {
            int at = line / height * size * pixels + line % height * width;
            float[] table = Table(Take(questions, at, 1), Take(k, at, 1)), from = Take(v, at, 0), y = new float[width * size];
            for (int q = 0; q < width; q++)
                for (int p = 0; p < width; p++) TensorPrimitives.MultiplyAdd(Place(from, p), table[q * width + p], Place(y, q), Place(y, q));
            AddTo(data, at, y, 0);
        });

        return MakeResult(data, Shape, [this, keys, values], result => () =>
        {
            foreach (var t in new[] { this, keys, values })
                if (t.NeedsGrad) t.EnsureGrad();
            // The tables are made again: kept, they would take more than everything else together.
            Parallel.For(0, lines, line =>
            {
                int at = line / height * size * pixels + line % height * width;
                float[] q = Take(questions, at, 1), key = Take(k, at, 1), from = Take(v, at, 0), d = Take(result.Grad!, at, 0), table = Table(q, key);
                float[] dq = new float[q.Length], dk = new float[q.Length], dv = new float[q.Length], slope = new float[width];
                for (int i = 0; i < width; i++)
                {
                    double along = 0;
                    for (int p = 0; p < width; p++)
                    {
                        slope[p] = TensorPrimitives.Dot(Place(d, i), Place(from, p));
                        along += (double)table[i * width + p] * slope[p];
                    }
                    for (int p = 0; p < width; p++)
                    {
                        float part = table[i * width + p], s = (float)(part * (slope[p] - along) * scale);
                        TensorPrimitives.MultiplyAdd(Place(d, i), part, Place(dv, p), Place(dv, p));
                        TensorPrimitives.MultiplyAdd(Place(key, p), s, Place(dq, i), Place(dq, i));
                        TensorPrimitives.MultiplyAdd(Place(q, i), s, Place(dk, p), Place(dk, p));
                    }
                }
                if (NeedsGrad) AddTo(Grad!, at, dq, -1);
                if (keys.NeedsGrad) AddTo(keys.Grad!, at, dk, -1);
                if (values.NeedsGrad) AddTo(values.Grad!, at, dv, 0);
            });
        }, op);

        Span<float> Place(float[] some, int place) => some.AsSpan(place * size, size);

        // One head in one row: the numbers of a place next to each other, turned by its position.
        float[] Take(float[] image, int at, int turn)
        {
            var some = new float[width * size];
            for (int i = 0; i < size; i++)
                for (int p = 0; p < width; p++) some[p * size + i] = image[at + i * pixels + p];
            Turn(some, turn);
            return some;
        }

        void AddTo(float[] image, int at, float[] some, int turn)
        {
            Turn(some, turn);
            for (int i = 0; i < size; i++)
                for (int p = 0; p < width; p++) image[at + i * pixels + p] += some[p * size + i];
        }

        void Turn(float[] some, int direction)
        {
            if (turns.Length == 0 || direction == 0) return;
            for (int p = 0; p < width; p++)
                for (int pair = 0; pair < size / 2; pair++)
                {
                    int i = p * size + 2 * pair, t = (pair * width + p) * 2;
                    float a = some[i], other = some[i + 1], cos = turns[t], sin = turns[t + 1] * direction;
                    (some[i], some[i + 1]) = (a * cos - other * sin, other * cos + a * sin);
                }
        }

        // How much each place (the rows) takes of each: the softmax of its scores.
        float[] Table(float[] q, float[] key)
        {
            var table = new float[width * width];
            var scores = new double[width];
            for (int i = 0; i < width; i++)
            {
                for (int p = 0; p < width; p++) scores[p] = TensorPrimitives.Dot(Place(q, i), Place(key, p)) * scale;
                double most = scores.Max(), sum = 0;
                for (int p = 0; p < width; p++) sum += scores[p] = Math.Exp(scores[p] - most);
                for (int p = 0; p < width; p++) table[i * width + p] = (float)(scores[p] / sum);
            }
            return table;
        }
    }

    /// <summary>
    /// Opens and closes whole heads: [N, C·H·W] times a gate of [N, heads·H·W], in which one number counts for all <c>channels / heads</c> numbers of its head.
    /// The same as repeating the gate and then <see cref="Mul(Tensor)"/>, without keeping the repeated one.
    /// </summary>
    public Tensor GateHeads(Tensor gate, int heads, int channels, int height, int width)
    {
        CheckRank2(this);
        CheckRank2(gate);
        if (heads < 1 || channels < 1 || height < 1 || width < 1 || channels % heads != 0 || Cols != channels * height * width || gate.Rows != Rows || gate.Cols != heads * height * width)
            throw new ArgumentException($"GateHeads: [{Rows}, {Cols}] and a gate of [{gate.Rows}, {gate.Cols}] are not {channels} channels and {heads} heads of {height} x {width}.");
        var op = new GateHeadsOp(heads, channels, height, width);
        if (WithoutNumbers(Shape, [this, gate], op) is { } recorded) return recorded;
        int size = channels / heads, pixels = height * width;
        var data = new float[Length];
        for (int c = 0; c < Rows * channels; c++)
            TensorPrimitives.Multiply(Data.AsSpan(c * pixels, pixels), gate.Data.AsSpan(c / size * pixels, pixels), data.AsSpan(c * pixels, pixels));

        return MakeResult(data, Shape, [this, gate], result => () =>
        {
            if (NeedsGrad) EnsureGrad();
            if (gate.NeedsGrad) gate.EnsureGrad();
            for (int c = 0; c < Rows * channels; c++)
            {
                var d = result.Grad!.AsSpan(c * pixels, pixels);
                if (NeedsGrad) Accumulate(d, gate.Data.AsSpan(c / size * pixels, pixels), Grad!.AsSpan(c * pixels, pixels));
                if (gate.NeedsGrad) Accumulate(d, Data.AsSpan(c * pixels, pixels), gate.Grad!.AsSpan(c / size * pixels, pixels));
            }
        }, op);

        static void Accumulate(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> sum) => TensorPrimitives.MultiplyAdd(a, b, sum, sum);
    }
}
