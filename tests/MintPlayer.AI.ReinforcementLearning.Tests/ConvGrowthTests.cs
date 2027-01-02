using MintPlayer.AI.ReinforcementLearning.Core.Nn;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Random;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary>Networks of convolutions that become wider and deeper without losing what they learned (#93).</summary>
public class ConvGrowthTests
{
    private const int H = 4, W = 6;

    private static Xoshiro256StarStar Rng(ulong seed = 7) => new(seed);

    private static Tensor Noise(int n, int channels, int seed = 1)
    {
        var random = new System.Random(seed);
        return new Tensor([.. Enumerable.Range(0, n * channels * H * W).Select(_ => random.NextSingle() * 2f - 1f)], n, channels * H * W);
    }

    /// <summary>
    /// A U-Net of one level with everything that can grow in it: an ordinary convolution, a depthwise layer with batch normalization,
    /// residual blocks, a layer along the width, a transposed convolution, a skip connection, and group normalizations.
    /// </summary>
    private sealed class UNet
    {
        private const int Group = 2;
        private readonly int _channels;
        private readonly Conv2DLayer _in, _down, _out;
        private readonly GroupNorm _inNorm, _downNorm, _bothNorm;
        private readonly DepthwiseConv2DLayer _depth;
        private readonly BatchNorm2D _depthNorm;
        private readonly WidthLinearLayer _wide;
        private readonly (Conv1x1Layer Layer, GroupNorm Norm)[] _blocks;
        private readonly ConvTranspose2DLayer _up;
        private readonly Conv1x1Layer _last;

        public UNet(int channels, int blocks, Xoshiro256StarStar rng)
        {
            int c = _channels = channels;
            _in = new(new(2, H, W, c, 3, 3, PadH: 1, PadW: 1), rng);
            _inNorm = new(c / Group, c);
            _down = new(new(c, H, W, 2 * c, 2, 2, 2, 2), rng);
            _downNorm = new(2 * c / Group, 2 * c);
            _depth = new(new(2 * c, H / 2, W / 2, 2 * c, 3, 3, PadH: 1, PadW: 1), rng);
            _depthNorm = new(2 * c);
            _wide = new(2 * c, H / 2, W / 2, W / 2, rng);
            _blocks = [.. Enumerable.Range(0, blocks).Select(_ => (new Conv1x1Layer(2 * c, 2 * c, H / 2, W / 2, rng), new GroupNorm(2 * c / Group, 2 * c)))];
            _up = new(new(2 * c, H / 2, W / 2, c, 2, 2, 2, 2), rng);
            _bothNorm = new(2 * c / Group, 2 * c);
            _out = new(new(2 * c, H, W, c, 3, 3, PadH: 1, PadW: 1), rng);
            _last = new(c, 2, H, W, rng);
        }

        public bool Training { set => _depthNorm.Training = value; }

        public Tensor Forward(Tensor x)
        {
            var skip = _inNorm.Forward(_in.Forward(x)).Relu();
            var y = _downNorm.Forward(_down.Forward(skip)).Relu();
            y = _depthNorm.Forward(_depth.Forward(y)).Relu();
            y = y.Add(_wide.Forward(y));
            foreach (var (layer, norm) in _blocks) y = y.Add(norm.Forward(layer.Forward(y)).Relu());
            y = _bothNorm.Forward(_up.Forward(y).ConcatChannels(skip, _channels, _channels, H, W));
            return _last.Forward(_out.Forward(y).Relu());
        }

        /// <summary>A larger network that knows what this one knows.</summary>
        public UNet Grow(int channels, int blocks, float noise, ulong seed, float quiet = 0.01f)
        {
            var (large, rng) = (new UNet(channels, blocks, Rng(99)), Rng(seed));
            ChannelMap one = ChannelMap.Widen(_channels, channels, Group), two = ChannelMap.Widen(2 * _channels, 2 * channels, Group), both = ChannelMap.Concat(one, one), ends = ChannelMap.Same(2);
            Net2Net.Widen(_in, large._in, ends, one, noise, rng);
            Net2Net.Widen(_inNorm, large._inNorm, one);
            Net2Net.Widen(_down, large._down, one, two, noise, rng);
            Net2Net.Widen(_downNorm, large._downNorm, two);
            Net2Net.Widen(_depth, large._depth, two, two, noise, rng);
            Net2Net.Widen(_depthNorm, large._depthNorm, two);
            Net2Net.Copy(_wide, large._wide);
            for (int i = 0; i < blocks; i++)
                if (i >= _blocks.Length) Net2Net.Quiet(large._blocks[i].Norm, quiet);
                else
                {
                    Net2Net.Widen(_blocks[i].Layer, large._blocks[i].Layer, two, two, noise, rng);
                    Net2Net.Widen(_blocks[i].Norm, large._blocks[i].Norm, two);
                }
            Net2Net.Widen(_up, large._up, two, one, noise, rng);
            Net2Net.Widen(_bothNorm, large._bothNorm, both);
            Net2Net.Widen(_out, large._out, both, one, noise, rng);
            Net2Net.Widen(_last, large._last, one, ends, noise, rng);
            return large;
        }

        public Tensor[] Parameters() => [.. new IModule[] { _in, _inNorm, _down, _downNorm, _depth, _depthNorm, _wide }.Concat(_blocks.SelectMany(b => new IModule[] { b.Layer, b.Norm })).Concat([_up, _bothNorm, _out, _last]).SelectMany(m => m.Parameters())];
        public Tensor[] Buffers() => [.. _depthNorm.Buffers()];

        public (Tensor Loss, Tensor[] Inputs) Record()
        {
            Tensor[] inputs = [Tensor.Zeros(1, 2 * H * W), Tensor.Zeros(1, 2 * H * W), Tensor.Zeros(1, 2 * H * W)];
            using (GradMode.ShapesOnly()) return (Forward(inputs[0]).SquaredLoss(inputs[1], inputs[2]), inputs);
        }
    }

    /// <summary>A small network that has learned something, so that its statistics are not those of the beginning.</summary>
    private static UNet Trained(IlgpuBackend backend, out float[][] batch, out float loss)
    {
        var net = new UNet(4, 1, Rng());
        batch = [Noise(4, 2).Data, Noise(4, 2, 2).Data, [.. Enumerable.Repeat(1f, 4 * 2 * H * W)]];
        loss = Train(backend, net, batch, 60)[^1];
        return net;
    }

    private static float[] Train(IlgpuBackend backend, UNet net, float[][] batch, int steps)
    {
        var (loss, inputs) = net.Record();
        using var trainer = new DeviceGraphTrainer(backend, loss, inputs, net.Parameters(), net.Buffers(), 4, new(WeightDecay: 0f));
        float[] losses = [.. Enumerable.Range(0, steps).Select(_ => trainer.Step(batch, 3e-3f))];
        trainer.CopyToNetwork(average: false);
        return losses;
    }

    [Theory]
    [InlineData(8, 1)] // twice as wide
    [InlineData(6, 1)] // one and a half times, so some channels are there twice and others once
    [InlineData(4, 3)] // deeper
    [InlineData(10, 2)]
    public void Without_noise_a_larger_network_gives_the_same(int channels, int blocks)
    {
        using var backend = new IlgpuBackend(preferCpu: true);
        var small = Trained(backend, out _, out _);
        var large = small.Grow(channels, blocks, noise: 0f, seed: 1, quiet: 0f);
        foreach (bool training in new[] { true, false })
        {
            (small.Training, large.Training) = (training, training);
            ConvGoldenTests.Close(small.Forward(Noise(3, 2, 5)).Data, large.Forward(Noise(3, 2, 5)).Data, 1e-5, training ? "training" : "use");
        }
    }

    [Fact]
    public void Growing_does_not_disturb_the_training()
    {
        using var backend = new IlgpuBackend(preferCpu: true);
        var small = Trained(backend, out var batch, out float before);
        var large = small.Grow(8, 2, noise: 0.05f, seed: 1);
        var losses = Train(backend, large, batch, 60);
        float fresh = Train(backend, new UNet(8, 2, Rng(3)), batch, 1)[0];
        Assert.True(losses[0] - before < 0.1f * (fresh - before), $"The loss went from {before} to {losses[0]}; a new network begins at {fresh}.");
        Assert.True(losses[^1] < 0.9f * before, $"After growing, the loss went from {before} to {losses[^1]}.");
    }

    [Fact]
    public void Only_copies_get_noise_and_the_seed_decides()
    {
        var old = new Conv2DLayer(new(2, H, W, 2, 3, 3), Rng());
        Conv2DLayer Grown(ulong seed)
        {
            var layer = new Conv2DLayer(new(2, H, W, 3, 3, 3), Rng(50));
            Net2Net.Widen(old, layer, ChannelMap.Same(2), ChannelMap.Widen(2, 3), 0.05f, Rng(seed));
            return layer;
        }
        Conv2DLayer a = Grown(1), same = Grown(1), other = Grown(2);
        Assert.Equal(a.Weight.Data, same.Weight.Data);
        Assert.NotEqual(a.Weight.Data, other.Weight.Data);
        for (int i = 0; i < 2 * 9; i++)
        {
            float first = old.Weight.Data[i * 2];
            Assert.Equal(first, a.Weight.Data[i * 3]);
            Assert.Equal(old.Weight.Data[i * 2 + 1], a.Weight.Data[i * 3 + 1]);
            Assert.NotEqual(first, a.Weight.Data[i * 3 + 2]);
            Assert.InRange(a.Weight.Data[i * 3 + 2] / first, 0.95f, 1.05f);
        }
        Assert.Equal(old.Bias.Data[0], a.Bias.Data[2]);
    }

    [Fact]
    public void What_cannot_stay_the_same_is_refused()
    {
        Assert.Throws<ArgumentException>(() => ChannelMap.Widen(4, 3));
        Assert.Throws<ArgumentException>(() => ChannelMap.Widen(4, 6, 4));
        Net2Net.Widen(new GroupNorm(2, 4), new GroupNorm(3, 6), ChannelMap.Widen(4, 6, 2));
        // A group with channels of two layers would become one of the first and one of the second.
        var across = ChannelMap.Concat(ChannelMap.Widen(2, 4), ChannelMap.Widen(2, 4));
        Assert.Throws<ArgumentException>(() => Net2Net.Widen(new GroupNorm(1, 4), new GroupNorm(2, 8), across));
        // The size of a place is taken over all channels, and these do not all count twice.
        Net2Net.Widen(new RmsNorm(4, H, W), new RmsNorm(8, H, W), ChannelMap.Widen(4, 8));
        Assert.Throws<ArgumentException>(() => Net2Net.Widen(new RmsNorm(4, H, W), new RmsNorm(6, H, W), ChannelMap.Widen(4, 6)));
        // As many groups as before, but twice as large.
        Assert.Throws<ArgumentException>(() => Net2Net.Widen(new GroupNorm(2, 4), new GroupNorm(2, 8), ChannelMap.Widen(4, 8)));
        var depth = new DepthwiseConv2DLayer(new(2, H, W, 2, 3, 3), Rng());
        Assert.Throws<ArgumentException>(() => Net2Net.Widen(depth, depth, ChannelMap.Same(2), ChannelMap.Widen(2, 4), 0f, Rng()));
    }
}
