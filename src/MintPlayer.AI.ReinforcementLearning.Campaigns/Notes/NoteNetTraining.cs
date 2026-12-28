using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Onnx;

namespace MintPlayer.AI.ReinforcementLearning.Campaigns.Notes;

/// <summary>Recordings of a <see cref="NoteNet"/>, from which it is compiled for the device.</summary>
public static class NoteNetTraining
{
    /// <summary>The network and its loss, with a batch of one. The inputs are: the picture of the sound, the targets, and the weight of each target.</summary>
    public static (Tensor Loss, Tensor[] Inputs) Record(NoteNet net)
    {
        Tensor[] inputs = [Tensor.Zeros(1, net.Shape.InputSize), Tensor.Zeros(1, net.Shape.OutputSize), Tensor.Zeros(1, net.Shape.OutputSize)];
        return (Recorded(net, training: true, () => net.Forward(inputs[0]).BceWithLogits(inputs[1], inputs[2])), inputs);
    }

    /// <summary>The network as it is used, without a loss.</summary>
    public static (Tensor Output, Tensor Input) RecordUse(NoteNet net)
    {
        var input = Tensor.Zeros(1, net.Shape.InputSize);
        return (Recorded(net, training: false, () => net.Forward(input)), input);
    }

    /// <summary>To write the network to an ONNX file and to read it, with the names of the PyTorch script.</summary>
    public static OnnxNetwork Onnx(NoteNet net)
    {
        var (output, input) = RecordUse(net);
        return new(output, input, [NoteNetShape.Harmonics, net.Shape.Frames, net.Shape.Bins], net.NamedParameters().Concat(net.NamedBuffers()));
    }

    /// <summary>Running a network in training moves its statistics, which a recording of silence must not do.</summary>
    private static Tensor Recorded(NoteNet net, bool training, Func<Tensor> run)
    {
        var (mode, statistics) = (net.Training, net.Buffers().Select(b => b.Data.ToArray()).ToArray());
        net.Training = training;
        try
        {
            return run();
        }
        finally
        {
            net.Training = mode;
            foreach (var (buffer, before) in net.Buffers().Zip(statistics)) before.CopyTo(buffer.Data, 0);
        }
    }
}
