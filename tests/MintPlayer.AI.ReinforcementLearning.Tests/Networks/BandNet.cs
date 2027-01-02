using MintPlayer.AI.ReinforcementLearning.Core.Nn;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Onnx;

namespace MintPlayer.AI.ReinforcementLearning.Tests.Networks;

/// <summary>
/// What the two example networks with bands have in common: a sound of [moments, tones] goes in, and the same number of moments
/// comes out. The tones are divided into bands of <paramref name="ins"/>, and into <paramref name="outs"/> at the end.
/// </summary>
public abstract class BandNet(int moments, int[] ins, int[] outs)
{
    private readonly List<(string Name, IModule Layer)> _layers = [];
    private readonly int _inputs = moments * ins.Sum(), _outputs = moments * outs.Sum();

    public int[] InputShape { get; } = [1, moments, ins.Sum()];

    public abstract Tensor Forward(Tensor sound);

    public IEnumerable<(string Name, Tensor Tensor)> NamedParameters()
        => _layers.SelectMany(l => l.Layer.Parameters().Zip(l.Layer is RmsNorm or BandRmsNorm ? ["gamma"] : new[] { "weight", "bias" }, (tensor, name) => ($"{l.Name}.{name}", tensor)));

    public IEnumerable<Tensor> Parameters() => NamedParameters().Select(p => p.Tensor);

    /// <summary>The network and its loss with a batch of one. The inputs are the sound, the right answer, and the weight of each number.</summary>
    public (Tensor Loss, Tensor Output, Tensor[] Inputs) Record()
    {
        Tensor[] inputs = [Tensor.Zeros(1, _inputs), Tensor.Zeros(1, _outputs), Tensor.Zeros(1, _outputs)];
        using (GradMode.ShapesOnly())
        {
            var output = Forward(inputs[0]);
            return (output.L1Loss(inputs[1], inputs[2]), output, inputs);
        }
    }

    public OnnxNetwork Onnx(long largestTable = 1 << 27)
    {
        var (_, output, inputs) = Record();
        return new(output, inputs[0], InputShape, NamedParameters()) { LargestTable = largestTable };
    }

    protected T Layer<T>(string name, T layer) where T : IModule
    {
        _layers.Add((name, layer));
        return layer;
    }
}
