using System.Buffers.Binary;
using System.Text;

namespace MintPlayer.AI.ReinforcementLearning.Core.Onnx;

/// <summary>Writes the protobuf wire format, as much of it as an ONNX file needs. A message is built, and then put in another.</summary>
internal sealed class ProtoMessage
{
    private readonly MemoryStream _bytes = new();

    public ProtoMessage Int(int field, long value)
    {
        Key(field, 0);
        Varint((ulong)value);
        return this;
    }

    public ProtoMessage Float(int field, float value)
    {
        Key(field, 5);
        Span<byte> four = stackalloc byte[4];
        BinaryPrimitives.WriteSingleLittleEndian(four, value);
        _bytes.Write(four);
        return this;
    }

    public ProtoMessage Bytes(int field, ReadOnlySpan<byte> value)
    {
        Key(field, 2);
        Varint((ulong)value.Length);
        _bytes.Write(value);
        return this;
    }

    public ProtoMessage Text(int field, string value) => Bytes(field, Encoding.UTF8.GetBytes(value));
    public ProtoMessage Message(int field, ProtoMessage value) => Bytes(field, value._bytes.GetBuffer().AsSpan(0, (int)value._bytes.Length));
    public void CopyTo(Stream stream) => _bytes.WriteTo(stream);

    private void Key(int field, int wire) => Varint((ulong)(field << 3 | wire));

    private void Varint(ulong value)
    {
        for (; value > 127; value >>= 7) _bytes.WriteByte((byte)(value | 128));
        _bytes.WriteByte((byte)value);
    }
}

/// <summary>One field of a message: a number, or the bytes of a text, a message or packed numbers.</summary>
internal readonly record struct ProtoField(int Number, int Wire, ulong Value, ReadOnlyMemory<byte> Bytes)
{
    public string Text => Encoding.UTF8.GetString(Bytes.Span);

    /// <summary>The fields of a message, in the order of the file.</summary>
    public static IEnumerable<ProtoField> Read(ReadOnlyMemory<byte> message)
    {
        for (int at = 0; at < message.Length;)
        {
            ulong key = Varint(message, ref at);
            int number = (int)(key >> 3), wire = (int)(key & 7);
            if (wire == 0)
            {
                yield return new(number, wire, Varint(message, ref at), default);
                continue;
            }
            ulong length = wire switch
            {
                1 => 8,
                2 => Varint(message, ref at),
                5 => 4,
                _ => throw new InvalidDataException("This is not an ONNX file, or it is damaged."),
            };
            if (length > (ulong)(message.Length - at)) throw new InvalidDataException("The ONNX file is damaged or cut off.");
            yield return new(number, wire, 0, message.Slice(at, (int)length));
            at += (int)length;
        }
    }

    /// <summary>A repeated number: one by one, or packed together.</summary>
    public IEnumerable<long> Integers()
    {
        if (Wire == 0) yield return (long)Value;
        else for (int at = 0; at < Bytes.Length;) yield return (long)Varint(Bytes, ref at);
    }

    private static ulong Varint(ReadOnlyMemory<byte> bytes, ref int at)
    {
        ulong value = 0;
        for (int shift = 0; shift < 64; shift += 7)
        {
            if (at >= bytes.Length) break;
            byte b = bytes.Span[at++];
            value |= (ulong)(b & 127) << shift;
            if (b < 128) return value;
        }
        throw new InvalidDataException("The ONNX file is damaged or cut off.");
    }
}
