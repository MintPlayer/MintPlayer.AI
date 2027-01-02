using System.Text.Json;
using MintPlayer.AI.ReinforcementLearning.Core.Nn;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Random;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;
using MintPlayer.AI.ReinforcementLearning.Tests.Networks;
using static MintPlayer.AI.ReinforcementLearning.Tests.UNetOpsTests;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary>
/// Attention, its gates and layers without a bias (#92): against PyTorch (<c>tools/generate_bands_goldens.py</c>; positions with the package
/// rotary_embedding_torch), on the device and as ONNX. And that a network which is too large is refused before it starts.
/// </summary>
public class AttentionTests
{
    private const int C = 3, H = 6, W = 8;
    private static readonly JsonElement Golden = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "bands_golden.json"))).RootElement;

    private static IlgpuBackend Backend() => new(preferCpu: Environment.GetEnvironmentVariable("MINTPLAYER_TEST_GPU") != "1");
    private static Xoshiro256StarStar Rng(ulong seed = 7) => new(seed);

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void Attention_matches_PyTorch(int index)
    {
        var g = Golden.GetProperty("attention")[index];
        int heads = g.GetProperty("heads").GetInt32();
        float? rotary = g.GetProperty("rotary").GetBoolean() ? 10_000f : null;
        BandOpsTests.MatchesPyTorch(g, (x, s) =>
        {
            int c = s[0] / 3;
            Tensor Part(int i) => x.SliceChannels(i * c, c, s[0], s[1], s[2]);
            return Part(0).Attention(Part(1), Part(2), heads, c, s[1], s[2], rotary);
        });
    }

    [Fact]
    public void GateHeads_matches_PyTorch()
    {
        var g = Golden.GetProperty("gate");
        int heads = g.GetProperty("heads").GetInt32();
        BandOpsTests.MatchesPyTorch(g, (x, s) => x.SliceChannels(0, s[0] - heads, s[0], s[1], s[2]).GateHeads(x.SliceChannels(s[0] - heads, heads, s[0], s[1], s[2]), heads, s[0] - heads, s[1], s[2]));
    }

    [Fact]
    public void Conv1x1_without_a_bias_matches_PyTorch()
        => BandOpsTests.MatchesPyTorch(Golden.GetProperty("mix"), (x, s, w) => x.Conv1x1(w[0].Reshape(s[0], 2), null, s[0], 2), "weight");

    [Theory]
    [InlineData(1, 4, null)]
    [InlineData(2, 6, 10_000f)]
    [InlineData(5, 2, 100f)]
    public void Attention(int heads, int size, float? rotaryBase)
    {
        int c = heads * size;
        Conv1x1Layer q = new(C, c, H, W, Rng(1), bias: false), k = new(C, c, H, W, Rng(2), bias: false), v = new(C, c, H, W, Rng(3), bias: false), gate = new(C, heads, H, W, Rng(4)), last = new(c, 2, H, W, Rng(5), bias: false);
        OnDeviceAndInOnnx(x => last.Forward(q.Forward(x).Attention(k.Forward(x), v.Forward(x), heads, c, H, W, rotaryBase).GateHeads(gate.Forward(x).Sigmoid(), heads, c, H, W)), [2, H, W], Named(q, k, v, gate, last));
    }

    [Fact]
    public void One_result_can_be_question_key_and_value()
    {
        Conv1x1Layer a = new(C, 4, H, W, Rng(1)), b = new(4, 2, H, W, Rng(2));
        OnDeviceAndInOnnx(x =>
        {
            var y = a.Forward(x);
            return b.Forward(y.Attention(y, y, 2, 4, H, W, 10_000f));
        }, [2, H, W], Named(a, b));
    }

    [Fact]
    public void One_place_takes_from_itself_only()
    {
        // Rows of one place: what comes out is the value, and no score has a gradient.
        Conv1x1Layer q = new(C, 4, H * W, 1, Rng(1)), v = new(C, 4, H * W, 1, Rng(3));
        var x = new Tensor([.. Enumerable.Range(0, C * H * W).Select(i => MathF.Sin(i))], 1, C * H * W);
        ConvGoldenTests.Close(v.Forward(x).Data, q.Forward(x).Attention(q.Forward(x), v.Forward(x), 2, 4, H * W, 1, 10_000f).Data, 1e-6, "values");
        OnDeviceAndInOnnx(x =>
        {
            var y = v.Forward(x);
            return y.Attention(y, y, 2, 4, H * W, 1, 10_000f);
        }, [4, H, W], Named(v));
    }

    [Fact]
    public void Equal_scores_give_the_mean()
    {
        var x = new Tensor([.. Enumerable.Range(0, 4 * W).Select(i => MathF.Sin(i))], 1, 4 * W);
        var y = Tensor.Zeros(1, 4 * W).Attention(x, x, 1, 4, 1, W);
        for (int c = 0; c < 4; c++)
            for (int p = 0; p < W; p++) Assert.Equal(x.Data.Skip(c * W).Take(W).Average(), y.Data[c * W + p], 5);
    }

    /// <summary>Scores of about 10^10, far above what 16 bits can hold and what an exponent can take.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Extreme_scores_are_safe(bool half)
    {
        const int n = 1, size = 4, places = 6;
        Conv1x1Layer Times(float factor)
        {
            var layer = new Conv1x1Layer(size, size, 1, places, Rng(), bias: false);
            for (int i = 0; i < 16; i++) layer.Weight.Data[i] = i % 5 == 0 ? factor : 0f;
            return layer;
        }
        Conv1x1Layer q = Times(50_000), k = Times(-50_000), v = Times(1);
        var random = new System.Random(4);
        float[] sound = [.. Enumerable.Range(0, size * places).Select(_ => random.NextSingle() * 2 - 1)];
        Tensor[] inputs = [Tensor.Zeros(1, sound.Length), Tensor.Zeros(1, sound.Length), Tensor.Zeros(1, sound.Length)];
        Tensor Network(Tensor x) => q.Forward(x).Attention(k.Forward(x), v.Forward(x), 1, size, 1, places);
        var output = Network(inputs[0]);
        var expected = Network(new Tensor(sound, n, sound.Length));
        Assert.All(expected.Data, y => Assert.Contains(sound, s => Math.Abs(s - y) < 1e-6)); // each place takes from one other

        using var backend = Backend();
        using var trainer = new DeviceGraphTrainer(backend, output.L1Loss(inputs[1], inputs[2]), inputs, [q.Weight, k.Weight, v.Weight], [], n, new(HalfPrecision: half));
        var (loss, gradients) = trainer.DebugGradients([sound, new float[sound.Length], [.. Enumerable.Repeat(1f, sound.Length)]]);
        Assert.True(float.IsFinite(loss));
        Assert.All(gradients.SelectMany(g => g), g => Assert.True(float.IsFinite(g)));
        using var forward = trainer.CreateForward(output, inputs[0], n, average: false);
        ConvGoldenTests.Close(expected.Data, forward.Run(sound), half ? 1e-3 : 1e-6, "output");
    }

    [Fact]
    public void Wrong_sizes_are_refused()
    {
        var x = Tensor.Zeros(2, 12 * H * W);
        Assert.Throws<ArgumentException>(() => x.Attention(x, Tensor.Zeros(2, 6 * H * W), 2, 12, H, W));
        Assert.Throws<ArgumentException>(() => x.Attention(x, x, 5, 12, H, W));
        Assert.Throws<ArgumentException>(() => x.Attention(x, x, 4, 12, H, W, rotaryBase: 10_000f)); // three numbers in a head make no pairs
        Assert.Throws<ArgumentException>(() => x.GateHeads(Tensor.Zeros(2, 3 * H * W), 2, 12, H, W));
        Assert.Throws<InvalidOperationException>(() => new Conv1x1Layer(2, 2, H, W, Rng(), bias: false).Bias);
    }

    // ── memory ──

    [Fact]
    public void What_does_not_fit_is_refused_at_the_start_with_its_sizes()
    {
        var net = new AttentionNet(AttentionNetShape.Small(2, 4), Rng());
        var (loss, output, inputs) = net.Record();
        using var backend = new IlgpuBackend(preferCpu: true);
        DeviceGraphTrainer Trainer(int batch) => new(backend, loss, inputs, net.Parameters(), [], batch, new());
        var needs = DeviceGraphTrainer.Measure(backend, loss, inputs, net.Parameters(), [], 8, new());
        Assert.True(needs.Tables > 0 && needs.Tables < needs.Intermediate && needs.Total > needs.Intermediate);

        backend.FreeMemory = () => needs.Total - 1;
        var refusal = Assert.Throws<InvalidOperationException>(() => Trainer(8));
        Assert.Contains("batch of 8", refusal.Message);
        Assert.Contains(needs.ToString(), refusal.Message);
        backend.FreeMemory = () => 100; // not even the weights
        Assert.Throws<InvalidOperationException>(() => Trainer(8));

        backend.FreeMemory = () => needs.Total;
        using var trainer = Trainer(8);
        Assert.Equal(needs, trainer.Memory);
        backend.FreeMemory = () => 100;
        Assert.Throws<InvalidOperationException>(() => trainer.CreateForward(output, inputs[0], 8, average: false));
    }

    [Fact]
    public void Memory_that_is_not_taken_from_the_card_is_noticed()
    {
        const long gigabyte = 1L << 30;
        var needs = new DeviceMemory(0, 0, 0, 0, 2 * gigabyte, 0);
        needs.Confirm(5 * gigabyte, 3 * gigabyte, 4);
        needs.Confirm(null, null, 4); // not known, as on a processor
        new DeviceMemory(0, 0, 0, 0, 1000, 0).Confirm(4 * gigabyte, 5 * gigabyte, 4); // another program gave some back meanwhile
        Assert.Throws<InvalidOperationException>(() => needs.Confirm(5 * gigabyte, 4 * gigabyte, 4));
    }
}
