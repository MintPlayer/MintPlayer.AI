using System.Buffers.Binary;
using System.Runtime.InteropServices;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;

namespace MintPlayer.AI.ReinforcementLearning.Core.Onnx;

/// <summary>
/// A network as an ONNX file, to exchange it with Python and with the browser (PLAN M76.6). It is made from a recording:
/// run the network once <b>as it is used</b>, not in training, and give the output. <see cref="Write"/> then writes that
/// graph with the weights of the moment, for batches of any size; <see cref="Read"/> takes the weights out of a file and
/// puts them in the network.
/// <para>
/// A checkpoint is something else: only that has what is needed to go on training.
/// </para>
/// </summary>
public sealed class OnnxNetwork
{
    private const int IrVersion = 8, Opset = 17, FloatType = 1, IntegerType = 7;

    private readonly Tensor _output;
    private readonly IReadOnlyList<(string Name, Tensor Tensor, int[] Shape)> _inputs;
    private readonly List<Tensor> _order = [];
    /// <summary>What the file has under a name: the tensor, its sizes there, and whether its two sizes change places.</summary>
    private readonly Dictionary<Tensor, (string Name, int[] Dims, bool Turned)> _stored = [];

    /// <param name="output">The recorded output; the graph behind it consists of operations with a <see cref="TensorOp"/>.</param>
    /// <param name="inputShape">[channels, height, width] of one example.</param>
    /// <param name="stored">Every weight and statistic with its name in the file.</param>
    public OnnxNetwork(Tensor output, Tensor input, int[] inputShape, IEnumerable<(string Name, Tensor Tensor)> stored)
        : this(output, [("input", input, inputShape)], stored) { }

    /// <param name="output">The recorded output; the graph behind it consists of operations with a <see cref="TensorOp"/>.</param>
    /// <param name="inputs">What goes in, each with its name in the file and [channels, height, width] of one example.</param>
    /// <param name="stored">Every weight and statistic with its name in the file.</param>
    public OnnxNetwork(Tensor output, IReadOnlyList<(string Name, Tensor Tensor, int[] Shape)> inputs, IEnumerable<(string Name, Tensor Tensor)> stored)
    {
        foreach (var (name, input, shape) in inputs)
            if (shape is not [> 0, > 0, > 0] || shape[0] * shape[1] * shape[2] != input.Cols) throw new ArgumentException($"The sizes of the input '{name}' must be [channels, height, width] of one example.");
        (_output, _inputs) = (output, inputs);
        var names = stored.ToDictionary(s => s.Tensor, s => s.Name);
        var taken = names.Values.Append("output").ToHashSet();
        foreach (var (name, _, _) in inputs)
            if (!taken.Add(name)) throw new ArgumentException($"The name '{name}' is used twice.");
        var seen = new HashSet<Tensor>(inputs.Select(i => i.Tensor));
        Visit(output);
        foreach (var (name, input, _) in inputs)
            if (input != output && !_order.Any(t => t.Parents.Contains(input))) throw new ArgumentException($"The output does not use the input '{name}'.");

        void Visit(Tensor tensor)
        {
            if (!seen.Add(tensor)) return;
            if (tensor.Parents.Count == 0)
                throw new ArgumentException($"A tensor of {string.Join('x', tensor.Shape)} is neither an input nor made by the network. An operation on inputs alone leaves no trace: give its outcome as an input.");
            switch (tensor.Op)
            {
                case ConvOp { Depthwise: true, Shape: var s }:
                    Keep(tensor.Parents[1], [s.InC, 1, s.KH, s.KW]);
                    Keep(tensor.Parents[2], [s.OutC]);
                    break;
                case ConvOp { Shape: var s }: // [inputs, outputs] here, outputs first there
                    Keep(tensor.Parents[1], [s.OutC, s.InC, s.KH, s.KW], turned: true);
                    if (tensor.Parents.Count > 2) Keep(tensor.Parents[2], [s.OutC]);
                    break;
                case BatchNormOp { Training: true }:
                    throw new ArgumentException("This recording is of a network in training. Record it as it is used.");
                case BatchNormOp norm:
                    foreach (var t in new[] { tensor.Parents[1], tensor.Parents[2], norm.RunningMean, norm.RunningVariance }) Keep(t, [norm.Channels]);
                    break;
                case ChannelOffsetOp offset:
                    Keep(tensor.Parents[1], [1, offset.Channels, 1, offset.Width]);
                    break;
                case ConvTransposeOp { Shape: var s }: // [outputs, inputs] here, inputs first there
                    Keep(tensor.Parents[1], [s.InC, s.OutC, s.KH, s.KW], turned: true);
                    Keep(tensor.Parents[2], [s.OutC]);
                    break;
                case WidthLinearOp wide: // a Linear of PyTorch: outputs first
                    Keep(tensor.Parents[1], [wide.OutWidth, wide.Width], turned: true);
                    Keep(tensor.Parents[2], [wide.OutWidth]);
                    break;
                case RmsNormOp or BandRmsNormOp:
                    Keep(tensor.Parents[1], [tensor.Parents[1].Length]);
                    break;
                case BandLinearOp:
                    foreach (var t in new[] { tensor.Parents[1], tensor.Parents[2] }) Keep(t, [t.Length]);
                    break;
                case GroupNormOp norm:
                    foreach (var t in new[] { tensor.Parents[1], tensor.Parents[2] }) Keep(t, [norm.Channels]);
                    break;
                case AddOp or MulOp or ReluOp or SigmoidOp or TanhOp or GeluOp or ConcatOp or SliceOp or ReshapeOp or PermuteOp or AttentionOp or GateHeadsOp:
                    break;
                default:
                    throw new NotSupportedException($"There is no ONNX for {tensor.Op?.ToString() ?? "an operation that does not describe itself"}.");
            }
            foreach (var parent in tensor.Parents.Where(p => !_stored.ContainsKey(p))) Visit(parent);
            _order.Add(tensor);
        }

        void Keep(Tensor tensor, int[] dims, bool turned = false)
        {
            if (!names.TryGetValue(tensor, out var name)) throw new ArgumentException($"A tensor of [{string.Join(", ", dims)}] that the network uses has no name.");
            _stored[tensor] = (name, dims, turned);
        }
    }

    /// <summary>
    /// The most bytes that the tables of an attention may take for one example; more are made in several steps, some rows in each. In a browser
    /// a graphics chip refuses pieces that are larger than this.
    /// </summary>
    internal long LargestTable { get; init; } = 1 << 27;

    /// <param name="metadata">Texts that travel with the network, such as the number of steps.</param>
    public void Write(Stream stream, string name, IReadOnlyDictionary<string, string>? metadata = null)
    {
        var graph = new ProtoMessage();
        var constants = new List<ProtoMessage>();
        var values = _inputs.ToDictionary(i => i.Tensor, i => i.Name);
        foreach (var (tensor, kept) in _stored) values[tensor] = kept.Name;
        var shapes = _inputs.ToDictionary(i => i.Tensor, i => i.Shape);
        foreach (var tensor in _order)
        {
            values[tensor] = tensor == _output ? "output" : $"t{values.Count}";
            int[] from = Divided(shapes[tensor.Parents[0]], tensor.Op!);
            // Here a picture is a row of numbers, and every operation says how it divides them. In a file the sizes belong to the numbers.
            var read = values;
            foreach (var (parent, dims) in tensor.Op is ConcatOp two ? [(tensor.Parents[0], from), (tensor.Parents[1], [two.ChannelsB, two.Height, two.Width])]
                : tensor.Op is GateHeadsOp gated ? [(tensor.Parents[0], from), (tensor.Parents[1], [gated.Heads, gated.Height, gated.Width])]
                : tensor.Op is AddOp or MulOp or AttentionOp ? tensor.Parents.Select(p => (p, from)).ToArray() : new[] { (tensor.Parents[0], from) })
            {
                if (tensor.Op is ReshapeOp || shapes[parent].SequenceEqual(dims) || read[parent] != values[parent]) continue;
                string other = $"{values[tensor]}_{"abc"[tensor.Parents.ToList().IndexOf(parent)]}";
                Resized(other, values[parent], dims);
                read = new(read) { [parent] = other };
            }
            shapes[tensor] = tensor.Op switch
            {
                ConvOp { Shape: { IsPointwise: true } s } => [s.OutC, from[1], from[2]],
                ConvOp { Shape: var s } => [s.OutC, s.OutH, s.OutW],
                ConvTransposeOp { Shape: var s } => [s.OutC, s.OutH, s.OutW],
                ConcatOp c => [c.ChannelsA + c.ChannelsB, c.Height, c.Width],
                WidthLinearOp wide => [wide.Channels, wide.Height, wide.OutWidth],
                BandLinearOp bands => [bands.Channels, bands.Height, bands.OutWidth],
                SliceOp slice => [slice.Count, slice.Height, slice.Width],
                ReshapeOp reshape => [.. reshape.Shape],
                PermuteOp permute => [.. permute.Order.Select(axis => permute.Shape[axis])],
                _ => from,
            };
            switch (tensor.Op)
            {
                case ReshapeOp:
                    Resized(values[tensor], read[tensor.Parents[0]], shapes[tensor]);
                    break;
                case SliceOp slice:
                    Cut(values[tensor], read[tensor.Parents[0]], slice.From, slice.Count, axis: 1);
                    break;
                case GeluOp:
                    Gelu(values[tensor], read[tensor.Parents[0]]);
                    break;
                case RmsNormOp norm:
                    Channels(tensor, norm, read);
                    break;
                case BandRmsNormOp norm:
                    BandNorm(tensor, norm, read);
                    break;
                case GateHeadsOp gate:
                    Gate(tensor, gate, read);
                    break;
                case AttentionOp attention:
                    Attention(tensor, attention, read);
                    break;
                case BandLinearOp bands:
                    Bands(tensor, bands, read);
                    break;
                case WidthLinearOp:
                    Wide(tensor, read);
                    break;
                case GroupNormOp norm:
                    Groups(tensor, norm, from, read);
                    break;
                default:
                    graph.Message(1, Node(tensor, read));
                    break;
            }
        }
        graph.Text(2, name);
        foreach (var (tensor, (id, dims, turned)) in _stored) graph.Message(5, Initializer(id, dims, turned ? Turn(tensor.Data, tensor.Rows) : tensor.Data));
        foreach (var constant in constants) graph.Message(5, constant);
        foreach (var (id, _, shape) in _inputs) graph.Message(11, Value(id, shape));
        graph.Message(12, Value("output", shapes[_output]));

        var model = new ProtoMessage().Int(1, IrVersion).Text(2, "MintPlayer.AI").Message(7, graph).Message(8, new ProtoMessage().Text(1, "").Int(2, Opset));
        foreach (var (key, value) in metadata ?? new Dictionary<string, string>()) model.Message(14, new ProtoMessage().Text(1, key).Text(2, value));
        model.CopyTo(stream);

        // These two are several nodes, as PyTorch writes them, so that the weights have its names and sizes.
        void Wide(Tensor tensor, Dictionary<Tensor, string> values)
        {
            string y = values[tensor];
            Add("Transpose", $"{y}_weight", [values[tensor.Parents[1]]]);
            Add("MatMul", $"{y}_product", [values[tensor.Parents[0]], $"{y}_weight"]);
            Add("Add", y, [$"{y}_product", values[tensor.Parents[2]]]);
        }

        // The size 0 means: as many examples as there were.
        void Resized(string output, string input, int[] dims)
        {
            constants.Add(Sizes($"{output}_sizes", [0, .. dims]));
            Add("Reshape", output, [input, $"{output}_sizes"]);
        }

        void Cut(string output, string input, int from, int count, int axis)
        {
            constants.Add(Sizes($"{output}_from", from));
            constants.Add(Sizes($"{output}_to", from + count));
            constants.Add(Sizes($"{output}_axis", axis));
            Add("Slice", output, [input, $"{output}_from", $"{output}_to", $"{output}_axis"]);
        }

        string Number(string name, float value)
        {
            constants.Add(Initializer(name, [], [value]));
            return name;
        }

        void Gelu(string y, string x)
        {
            Add("Mul", $"{y}_scaled", [x, Number($"{y}_root", 0.70710678f)]);
            Add("Erf", $"{y}_erf", [$"{y}_scaled"]);
            Add("Add", $"{y}_twice", [$"{y}_erf", Number($"{y}_one", 1f)]);
            Add("Mul", $"{y}_open", [x, $"{y}_twice"]);
            Add("Mul", y, [$"{y}_open", Number($"{y}_half", 0.5f)]);
        }

        // x / max(‖x‖, eps) · √size along an axis. In a file with 16 bits these steps have to stay in 32: the squares are too large for it, and eps too small.
        void Sized(string y, string x, int axis, int size, float eps)
        {
            Add("ReduceL2", $"{y}_size", [x], new ProtoMessage().Text(1, "axes").Int(20, 7).Int(8, axis));
            Add("Max", $"{y}_least", [$"{y}_size", Number($"{y}_eps", eps)]);
            Add("Div", $"{y}_unit", [x, $"{y}_least"]);
            Add("Mul", y, [$"{y}_unit", Number($"{y}_root", MathF.Sqrt(size))]);
        }

        void Channels(Tensor tensor, RmsNormOp norm, Dictionary<Tensor, string> values)
        {
            string y = values[tensor];
            Sized($"{y}_normalized", values[tensor.Parents[0]], axis: 1, norm.Channels, norm.Epsilon);
            constants.Add(Sizes($"{y}_axes", 1, 2));
            Add("Unsqueeze", $"{y}_scale", [values[tensor.Parents[1]], $"{y}_axes"]);
            Add("Mul", y, [$"{y}_normalized", $"{y}_scale"]);
        }

        void BandNorm(Tensor tensor, BandRmsNormOp norm, Dictionary<Tensor, string> values)
        {
            string y = values[tensor];
            var parts = new List<string>();
            int at = 0;
            foreach (int size in norm.Sizes)
            {
                string part = $"{y}_band{parts.Count}";
                Cut($"{part}_in", values[tensor.Parents[0]], at, size, axis: 3);
                Sized(part, $"{part}_in", axis: 3, size, norm.Epsilon);
                parts.Add(part);
                at += size;
            }
            Joined($"{y}_normalized", parts, axis: 3);
            Add("Mul", y, [$"{y}_normalized", values[tensor.Parents[1]]]);
        }

        void Gate(Tensor tensor, GateHeadsOp op, Dictionary<Tensor, string> values)
        {
            string y = values[tensor];
            Resized($"{y}_heads", values[tensor.Parents[0]], [op.Heads, op.Channels / op.Heads, op.Height, op.Width]);
            Resized($"{y}_gate", values[tensor.Parents[1]], [op.Heads, 1, op.Height, op.Width]);
            Add("Mul", $"{y}_gated", [$"{y}_heads", $"{y}_gate"]);
            Resized(y, $"{y}_gated", [op.Channels, op.Height, op.Width]);
        }

        void Attention(Tensor tensor, AttentionOp op, Dictionary<Tensor, string> values)
        {
            string y = values[tensor];
            var (size, width, turns) = (op.Size, op.Width, op.Turns());
            if (turns.Length > 0)
            {
                // x · cos + neighbour · ±sin, for every number of a head, every place, and any row
                constants.Add(Initializer($"{y}_cos", [size, 1, width], [.. Enumerable.Range(0, size * width).Select(i => turns[(i / width / 2 * width + i % width) * 2])]));
                constants.Add(Initializer($"{y}_sin", [size, 1, width], [.. Enumerable.Range(0, size * width).Select(i => turns[(i / width / 2 * width + i % width) * 2 + 1] * (i / width % 2 == 0 ? -1 : 1))]));
                constants.Add(Sizes($"{y}_neighbours", [.. Enumerable.Range(0, size).Select(i => i ^ 1)]));
            }
            Number($"{y}_scale", op.Scale);
            int rows = (int)Math.Clamp(LargestTable / (4L * op.Heads * width * width), 1, op.Height);
            var parts = new List<string>();
            for (int from = 0; from < op.Height; from += rows)
            {
                int count = Math.Min(rows, op.Height - from);
                string part = count == op.Height ? y : $"{y}_rows{from}";
                // [examples, heads, rows, places, numbers], and the keys with the last two the other way round
                string q = Head("q", 0, turned: true, 0, 1, 3, 4, 2), k = Head("k", 1, turned: true, 0, 1, 3, 2, 4), v = Head("v", 2, turned: false, 0, 1, 3, 4, 2);
                Add("MatMul", $"{part}_products", [q, k]);
                Add("Mul", $"{part}_scores", [$"{part}_products", $"{y}_scale"]);
                Add("Softmax", $"{part}_table", [$"{part}_scores"], new ProtoMessage().Text(1, "axis").Int(20, 2).Int(3, -1));
                Add("MatMul", $"{part}_taken", [$"{part}_table", v]);
                Order($"{part}_back", $"{part}_taken", 0, 1, 4, 2, 3);
                Resized(part, $"{part}_back", [op.Channels, count, width]);
                parts.Add(part);

                string Head(string name, int parent, bool turned, params int[] order)
                {
                    string x = values[tensor.Parents[parent]], id = $"{part}_{name}";
                    if (count < op.Height) Cut($"{id}_some", x, from, count, axis: 2);
                    Resized($"{id}_heads", count < op.Height ? $"{id}_some" : x, [op.Heads, size, count, width]);
                    string heads = $"{id}_heads";
                    if (turned && turns.Length > 0)
                    {
                        Add("Gather", $"{id}_other", [heads, $"{y}_neighbours"], new ProtoMessage().Text(1, "axis").Int(20, 2).Int(3, 2));
                        Add("Mul", $"{id}_straight", [heads, $"{y}_cos"]);
                        Add("Mul", $"{id}_across", [$"{id}_other", $"{y}_sin"]);
                        Add("Add", heads = $"{id}_turned", [$"{id}_straight", $"{id}_across"]);
                    }
                    Order(id, heads, order);
                    return id;
                }
            }
            if (parts.Count > 1) Joined(y, parts, axis: 2);

            void Order(string output, string input, params int[] order)
            {
                var axes = new ProtoMessage().Text(1, "perm").Int(20, 7);
                foreach (int axis in order) axes.Int(8, axis);
                Add("Transpose", output, [input], axes);
            }
        }

        void Bands(Tensor tensor, BandLinearOp op, Dictionary<Tensor, string> values)
        {
            string y = values[tensor];
            var parts = new List<string>();
            foreach (var b in op.Bands())
            {
                string part = $"{y}_band{parts.Count}";
                Cut($"{part}_in", values[tensor.Parents[0]], b.InAt, b.In, axis: 3);
                Cut($"{part}_flat", values[tensor.Parents[1]], b.WeightAt, b.In * b.Out, axis: 0);
                constants.Add(Sizes($"{part}_sizes", b.In, b.Out));
                Add("Reshape", $"{part}_weight", [$"{part}_flat", $"{part}_sizes"]);
                Add("MatMul", part, [$"{part}_in", $"{part}_weight"]);
                parts.Add(part);
            }
            Joined($"{y}_product", parts, axis: 3);
            Add("Add", y, [$"{y}_product", values[tensor.Parents[2]]]);
        }

        // A graphics chip takes only so many inputs in one step (WebGPU refused 62), so many parts are joined in several.
        void Joined(string output, List<string> parts, int axis)
        {
            const int most = 6;
            for (int round = 0; parts.Count > most; round++)
                parts = [.. parts.Chunk(most).Select((some, i) => some.Length == 1 ? some[0] : Join($"{output}_{round}_{i}", some))];
            Join(output, parts);

            string Join(string name, IEnumerable<string> some)
            {
                Add("Concat", name, [.. some], new ProtoMessage().Text(1, "axis").Int(20, 2).Int(3, axis));
                return name;
            }
        }

        void Groups(Tensor tensor, GroupNormOp norm, int[] shape, Dictionary<Tensor, string> values)
        {
            // GroupNormalization came after this opset: normalize every group as if it were a channel. A size of 0 means: as it was.
            string y = values[tensor];
            constants.Add(Sizes($"{y}_groups", 0, norm.Groups, -1));
            constants.Add(Sizes($"{y}_image", [0, .. shape]));
            constants.Add(Sizes($"{y}_axes", 1, 2));
            constants.Add(Initializer($"{y}_one", [norm.Groups], [.. Enumerable.Repeat(1f, norm.Groups)]));
            constants.Add(Initializer($"{y}_zero", [norm.Groups], new float[norm.Groups]));
            Add("Reshape", $"{y}_grouped", [values[tensor.Parents[0]], $"{y}_groups"]);
            Add("InstanceNormalization", $"{y}_normalized", [$"{y}_grouped", $"{y}_one", $"{y}_zero"], new ProtoMessage().Text(1, "epsilon").Int(20, 1).Float(2, norm.Epsilon));
            Add("Reshape", $"{y}_back", [$"{y}_normalized", $"{y}_image"]);
            Add("Unsqueeze", $"{y}_scale", [values[tensor.Parents[1]], $"{y}_axes"]);
            Add("Mul", $"{y}_scaled", [$"{y}_back", $"{y}_scale"]);
            Add("Unsqueeze", $"{y}_shift", [values[tensor.Parents[2]], $"{y}_axes"]);
            Add("Add", y, [$"{y}_scaled", $"{y}_shift"]);
        }

        void Add(string kind, string output, string[] inputs, params ProtoMessage[] attributes) => graph.Message(1, NodeOf(kind, output, inputs, attributes));
    }

    /// <summary>How an operation divides one example of its first input, when that has the sizes <paramref name="dims"/> in the file.</summary>
    private static int[] Divided(int[] dims, TensorOp op)
    {
        return op switch
        {
            ConvOp { Shape: { IsPointwise: true } s } => Channels(s.InC),
            ConvOp { Shape: var s } => [s.InC, s.InH, s.InW],
            ConvTransposeOp { Shape: var s } => [s.InC, s.InH, s.InW],
            ConcatOp c => [c.ChannelsA, c.Height, c.Width],
            WidthLinearOp wide => [wide.Channels, wide.Height, wide.Width],
            BandLinearOp bands => [bands.Channels, bands.Height, bands.Width],
            SliceOp slice => [slice.Channels, slice.Height, slice.Width],
            ChannelOffsetOp offset => [offset.Channels, offset.Height, offset.Width],
            BatchNormOp norm => Channels(norm.Channels),
            RmsNormOp norm => Channels(norm.Channels),
            BandRmsNormOp norm => [norm.Channels, norm.Height, norm.Width],
            GroupNormOp norm => Channels(norm.Channels),
            PermuteOp permute => [.. permute.Shape],
            AttentionOp a => [a.Channels, a.Height, a.Width],
            GateHeadsOp g => [g.Channels, g.Height, g.Width],
            _ => dims,
        };

        // These know their channels, but not how high and wide the image is.
        int[] Channels(int channels) => dims.Length == 3 && dims[0] == channels ? dims : [channels, 1, dims.Aggregate(1, (a, b) => a * b) / channels];
    }

    private static ProtoMessage NodeOf(string kind, string output, IEnumerable<string> inputs, IEnumerable<ProtoMessage> attributes)
    {
        var node = new ProtoMessage();
        foreach (string input in inputs) node.Text(1, input);
        node.Text(2, output).Text(3, output).Text(4, kind);
        foreach (var attribute in attributes) node.Message(5, attribute);
        return node;
    }

    /// <summary>Whole numbers, such as the sizes for a <c>Reshape</c>.</summary>
    private static ProtoMessage Sizes(string name, params int[] sizes)
        => new ProtoMessage().Int(1, sizes.Length).Int(2, IntegerType).Text(8, name).Bytes(9, MemoryMarshal.AsBytes(sizes.Select(s => (long)s).ToArray().AsSpan()));

    private static ProtoMessage Node(Tensor tensor, Dictionary<Tensor, string> values)
    {
        IEnumerable<Tensor> inputs = tensor.Parents;
        string kind;
        var attributes = new List<ProtoMessage>();
        switch (tensor.Op)
        {
            case ConvOp { Shape: var s, Depthwise: var depthwise }:
                kind = "Conv";
                Integers("dilations", s.DilationH, s.DilationW);
                attributes.Add(Attribute("group", 2).Int(3, depthwise ? s.InC : 1));
                Integers("kernel_shape", s.KH, s.KW);
                Integers("pads", s.PadH, s.PadW, s.PadH, s.PadW);
                Integers("strides", s.StrideH, s.StrideW);
                break;
            case BatchNormOp norm:
                kind = "BatchNormalization";
                inputs = inputs.Append(norm.RunningMean).Append(norm.RunningVariance);
                attributes.Add(Attribute("epsilon", 1).Float(2, norm.Epsilon));
                attributes.Add(Attribute("momentum", 1).Float(2, 1f - norm.Momentum)); // what stays, instead of what comes in
                break;
            case ConvTransposeOp { Shape: var s }:
                kind = "ConvTranspose";
                Integers("kernel_shape", s.KH, s.KW);
                Integers("pads", s.PadH, s.PadW, s.PadH, s.PadW);
                Integers("strides", s.StrideH, s.StrideW);
                break;
            case ConcatOp:
                kind = "Concat";
                attributes.Add(Attribute("axis", 2).Int(3, 1));
                break;
            case PermuteOp permute:
                kind = "Transpose";
                Integers("perm", [0, .. permute.Order.Select(axis => axis + 1)]);
                break;
            case ReluOp:
                kind = "Relu";
                break;
            case SigmoidOp:
                kind = "Sigmoid";
                break;
            case TanhOp:
                kind = "Tanh";
                break;
            case MulOp:
                kind = "Mul";
                break;
            case AddOp or ChannelOffsetOp:
                kind = "Add";
                break;
            default:
                throw new NotSupportedException($"There is no ONNX for {tensor.Op}.");
        }
        return NodeOf(kind, values[tensor], inputs.Select(i => values[i]), attributes);

        static ProtoMessage Attribute(string name, int type) => new ProtoMessage().Text(1, name).Int(20, type);
        void Integers(string name, params int[] numbers)
        {
            var attribute = Attribute(name, 7);
            foreach (int number in numbers) attribute.Int(8, number);
            attributes.Add(attribute);
        }
    }

    private static ProtoMessage Initializer(string name, int[] dims, float[] data)
    {
        var tensor = new ProtoMessage();
        foreach (int dim in dims) tensor.Int(1, dim);
        return tensor.Int(2, FloatType).Text(8, name).Bytes(9, MemoryMarshal.AsBytes(data.AsSpan()));
    }

    /// <summary>What goes in or comes out: any number of examples of this size.</summary>
    private static ProtoMessage Value(string name, int[] dims)
    {
        var shape = new ProtoMessage().Message(1, new ProtoMessage().Text(2, "batch"));
        foreach (int dim in dims) shape.Message(1, new ProtoMessage().Int(1, dim));
        return new ProtoMessage().Text(1, name).Message(2, new ProtoMessage().Message(1, new ProtoMessage().Int(1, FloatType).Message(2, shape)));
    }

    private static float[] Turn(float[] data, int rows)
    {
        int columns = data.Length / rows;
        var turned = new float[data.Length];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < columns; c++) turned[c * rows + r] = data[r * columns + c];
        return turned;
    }

    /// <summary>
    /// Puts the weights of a file in this network, whoever wrote it, as long as the names and the sizes are the same.
    /// Nothing is changed when something is missing. From PyTorch, export with <c>training=TrainingMode.PRESERVE</c> and
    /// <c>do_constant_folding=False</c>: otherwise it puts normalizations and convolutions together, and what comes out
    /// cannot be trained.
    /// </summary>
    /// <returns>The texts that travelled with it.</returns>
    public IReadOnlyDictionary<string, string> Read(Stream stream)
    {
        using var copy = new MemoryStream();
        stream.CopyTo(copy);
        var metadata = new Dictionary<string, string>();
        var found = new Dictionary<string, (int[] Dims, float[] Data)>();
        var same = new Dictionary<string, string>(); // numbers that are equal are kept once, with a second name
        foreach (var field in ProtoField.Read(copy.ToArray()))
            if (field.Number == 14)
            {
                var entry = ProtoField.Read(field.Bytes).ToArray();
                metadata[entry.First(e => e.Number == 1).Text] = entry.FirstOrDefault(e => e.Number == 2).Text;
            }
            else if (field is { Number: 7, Wire: 2 })
                foreach (var part in ProtoField.Read(field.Bytes))
                    if (part.Number == 5) ReadInitializer(part.Bytes, found);
                    else if (part.Number == 1)
                    {
                        var node = ProtoField.Read(part.Bytes).ToArray();
                        if (node.Any(n => n.Number == 4 && n.Text == "Identity")) same[node.First(n => n.Number == 2).Text] = node.First(n => n.Number == 1).Text;
                    }

        var ready = new List<(Tensor Tensor, float[] Data)>();
        foreach (var (tensor, (name, dims, turned)) in _stored)
        {
            string source = name;
            for (int i = 0; i <= same.Count && !found.ContainsKey(source) && same.TryGetValue(source, out var other); i++) source = other;
            if (!found.TryGetValue(source, out var value))
                throw new InvalidDataException($"The ONNX file has no '{name}'. It is another network, or it was exported for use only, with layers put together.");
            if (!value.Dims.SequenceEqual(dims)) throw new InvalidDataException($"'{name}' is [{string.Join(", ", value.Dims)}] in the ONNX file; this network has [{string.Join(", ", dims)}].");
            ready.Add((tensor, turned ? Turn(value.Data, dims[0]) : value.Data));
        }
        foreach (var (tensor, data) in ready) data.CopyTo(tensor.Data, 0);
        return metadata;
    }

    private static void ReadInitializer(ReadOnlyMemory<byte> message, Dictionary<string, (int[], float[])> found)
    {
        var dims = new List<int>();
        string name = "";
        ulong type = 0;
        ReadOnlyMemory<byte> data = default;
        foreach (var field in ProtoField.Read(message))
            switch (field.Number)
            {
                case 1: dims.AddRange(field.Integers().Select(d => checked((int)d))); break;
                case 2: type = field.Value; break;
                case 8: name = field.Text; break;
                case 4 or 9: data = field.Bytes; break; // packed or raw, the bytes are the same
            }
        if (type != FloatType) return; // sizes and the like
        var values = new float[data.Length / 4];
        for (int i = 0; i < values.Length; i++) values[i] = BinaryPrimitives.ReadSingleLittleEndian(data.Span[(i * 4)..]);
        if (values.Length != dims.Aggregate(1L, (a, b) => a * b)) throw new InvalidDataException($"'{name}' in the ONNX file does not have as many numbers as its sizes say.");
        found[name] = ([.. dims], values);
    }
}
