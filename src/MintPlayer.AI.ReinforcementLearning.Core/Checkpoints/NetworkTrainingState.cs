namespace MintPlayer.AI.ReinforcementLearning.Core.Checkpoints;

/// <summary>
/// All that is needed to continue the training of a network with <see cref="Nn.AdamW"/> exactly where it stopped, on the
/// CPU or on a GPU. Weights hold the parameters first and then the buffers, one after the other, in the order in which
/// the network names them; the moments cover the parameters only.
/// </summary>
/// <param name="Signature">What network it belongs to; a state for another one is refused.</param>
/// <param name="Average">The running average of <paramref name="Weights"/>; it counts when <paramref name="AverageUpdates"/> is above 0.</param>
/// <param name="LossScale">Of a training in half precision, and otherwise 0.</param>
/// <param name="GoodSteps">Steps in half precision since that scale changed.</param>
public sealed record NetworkTrainingState(string Signature, int Step, float[] Weights, float[] FirstMoments, float[] SecondMoments, float[] Average, int AverageUpdates,
    float LossScale = 0f, int GoodSteps = 0)
{
    private const string Kind = "network-training";
    private const int Version = 2;

    public void Write(BinaryWriter writer)
    {
        // Without a scale it is the file that older versions of this library can read too.
        CheckpointFormat.WriteHeader(writer, Kind, LossScale > 0f ? Version : 1);
        writer.Write(Signature);
        writer.Write(Step);
        writer.Write(AverageUpdates);
        foreach (var values in new[] { Weights, FirstMoments, SecondMoments, Average }) CheckpointFormat.WriteFloats(writer, values);
        if (LossScale <= 0f) return;
        writer.Write(LossScale);
        writer.Write(GoodSteps);
    }

    public static NetworkTrainingState Read(BinaryReader reader)
    {
        int version = CheckpointFormat.ReadHeader(reader, Kind, Version);
        string signature = reader.ReadString();
        int step = reader.ReadInt32(), updates = reader.ReadInt32();
        var state = new NetworkTrainingState(signature, step, CheckpointFormat.ReadFloats(reader), CheckpointFormat.ReadFloats(reader), CheckpointFormat.ReadFloats(reader), CheckpointFormat.ReadFloats(reader), updates);
        return version == 1 ? state : state with { LossScale = reader.ReadSingle(), GoodSteps = reader.ReadInt32() };
    }
}
