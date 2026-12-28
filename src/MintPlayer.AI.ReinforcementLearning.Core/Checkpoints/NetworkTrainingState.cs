namespace MintPlayer.AI.ReinforcementLearning.Core.Checkpoints;

/// <summary>
/// All that is needed to continue the training of a network with <see cref="Nn.AdamW"/> exactly where it stopped, on the
/// CPU or on a GPU. Weights hold the parameters first and then the buffers, one after the other, in the order in which
/// the network names them; the moments cover the parameters only.
/// </summary>
/// <param name="Signature">What network it belongs to; a state for another one is refused.</param>
/// <param name="Average">The running average of <paramref name="Weights"/>; it counts when <paramref name="AverageUpdates"/> is above 0.</param>
public sealed record NetworkTrainingState(string Signature, int Step, float[] Weights, float[] FirstMoments, float[] SecondMoments, float[] Average, int AverageUpdates)
{
    private const string Kind = "network-training";
    private const int Version = 1;

    public void Write(BinaryWriter writer)
    {
        CheckpointFormat.WriteHeader(writer, Kind, Version);
        writer.Write(Signature);
        writer.Write(Step);
        writer.Write(AverageUpdates);
        foreach (var values in new[] { Weights, FirstMoments, SecondMoments, Average }) CheckpointFormat.WriteFloats(writer, values);
    }

    public static NetworkTrainingState Read(BinaryReader reader)
    {
        CheckpointFormat.ReadHeader(reader, Kind, Version);
        string signature = reader.ReadString();
        int step = reader.ReadInt32(), updates = reader.ReadInt32();
        return new(signature, step, CheckpointFormat.ReadFloats(reader), CheckpointFormat.ReadFloats(reader), CheckpointFormat.ReadFloats(reader), CheckpointFormat.ReadFloats(reader), updates);
    }
}
