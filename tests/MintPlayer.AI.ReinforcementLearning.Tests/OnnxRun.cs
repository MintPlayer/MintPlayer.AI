using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary>Runs an ONNX file with ONNX Runtime, on the processor.</summary>
internal static class OnnxRun
{
    /// <param name="inputs">For each input its name, the numbers of all examples, and the sizes of one example.</param>
    public static float[] Run(byte[] model, params (string Name, float[] Data, int[] Shape)[] inputs)
    {
        using var options = new SessionOptions { IntraOpNumThreads = 1 };
        using var session = new InferenceSession(model, options);
        using var results = session.Run([.. inputs.Select(i => NamedOnnxValue.CreateFromTensor(i.Name,
            new DenseTensor<float>(i.Data, [i.Data.Length / i.Shape.Aggregate(1, (a, b) => a * b), .. i.Shape])))]);
        return results.Single().AsTensor<float>().ToArray();
    }
}
