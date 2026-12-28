using MintPlayer.AI.ReinforcementLearning.Core.Numerics;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary>
/// <see cref="Tensor.Conv2D(Tensor, Tensor, int, int, int, int, int, int, int, int)"/> must keep giving bit for bit
/// what it gave before M76, because the chess net trains through it. The class holds a frozen copy of that code and
/// compares against it. Stored bytes would not do: they differ between processors.
/// </summary>
public class Conv2DUnchangedTests
{
    [Theory]
    [InlineData(3, 18, 8, 8, 16, 3, 1, 1)] // the stem and the blocks of the chess net
    [InlineData(3, 16, 8, 8, 2, 1, 1, 0)]  // its policy head
    [InlineData(3, 16, 8, 8, 1, 1, 1, 0)]  // its value head
    [InlineData(2, 3, 9, 7, 5, 3, 2, 0)]
    [InlineData(1, 2, 6, 6, 4, 5, 1, 2)]
    public void Output_and_gradients_are_bitwise_what_they_were(int n, int inC, int h, int w, int outC, int k, int stride, int pad)
    {
        int kk = inC * k * k;
        int outH = (h + 2 * pad - k) / stride + 1, outW = (w + 2 * pad - k) / stride + 1;
        var random = new System.Random(n * 1000 + outC * 10 + k);
        float[] Noise(int length)
        {
            var values = new float[length];
            for (int i = 0; i < length; i++) values[i] = random.NextSingle() * 2f - 1f;
            return values;
        }

        var x = new Tensor(Noise(n * inC * h * w), n, inC * h * w) { RequiresGrad = true };
        var weight = new Tensor(Noise(kk * outC), kk, outC) { RequiresGrad = true };
        var bias = new Tensor(Noise(outC), outC) { RequiresGrad = true };
        var seed = Noise(n * outC * outH * outW); // the gradient that comes back into the convolution

        var y = x.Conv2D(weight, bias, inC, h, w, outC, k, k, stride, pad);
        y.Mul(new Tensor(seed, n, outC * outH * outW)).Sum().Backward();

        var frozen = Frozen(x.Data, weight.Data, bias.Data, seed, n, inC, h, w, outC, k, stride, pad, outH, outW);
        AssertBitwise(frozen.Y, y.Data);
        AssertBitwise(frozen.Dx, x.Grad!);
        AssertBitwise(frozen.Dw, weight.Grad!);
        AssertBitwise(frozen.Db, bias.Grad!);
    }

    private static void AssertBitwise(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(BitConverter.SingleToInt32Bits(expected[i]), BitConverter.SingleToInt32Bits(actual[i]));
    }

    // Conv2D as it was on 2026-12-28 (f9519aa). Do not tidy or share: its worth is that it does not follow the library.
    private static (float[] Y, float[] Dx, float[] Dw, float[] Db) Frozen(float[] x, float[] weight, float[] bias, float[] dOut,
        int n, int inC, int inH, int inW, int outC, int k, int stride, int pad, int outH, int outW)
    {
        int kk = inC * k * k, m = n * outH * outW, hw = outH * outW;
        var cols = new float[m * kk];
        void Each(Action<int, int> visit) // (position in cols, position in x or -1)
        {
            for (int img = 0; img < n; img++)
                for (int oh = 0; oh < outH; oh++)
                    for (int ow = 0; ow < outW; ow++)
                        for (int c = 0; c < inC; c++)
                            for (int kh = 0; kh < k; kh++)
                                for (int kw = 0; kw < k; kw++)
                                {
                                    int ih = oh * stride - pad + kh, iw = ow * stride - pad + kw;
                                    bool inside = ih >= 0 && ih < inH && iw >= 0 && iw < inW;
                                    visit((((img * outH) + oh) * outW + ow) * kk + (c * k + kh) * k + kw,
                                        inside ? ((img * inC + c) * inH + ih) * inW + iw : -1);
                                }
        }
        Each((to, from) => cols[to] = from < 0 ? 0f : x[from]);

        var outMat = new float[m * outC];
        Backend.Current.Gemm(cols, weight, outMat, m, kk, outC);
        var y = new float[n * outC * hw];
        var dOutMat = new float[m * outC];
        for (int img = 0; img < n; img++)
            for (int sp = 0; sp < hw; sp++)
                for (int oc = 0; oc < outC; oc++)
                {
                    y[(img * outC + oc) * hw + sp] = outMat[(img * hw + sp) * outC + oc] + bias[oc];
                    dOutMat[(img * hw + sp) * outC + oc] = dOut[(img * outC + oc) * hw + sp];
                }

        var dw = new float[kk * outC];
        Backend.Current.GemmTransposeA(cols, dOutMat, dw, m, kk, outC);
        var db = new float[outC];
        for (int i = 0; i < m; i++)
            for (int oc = 0; oc < outC; oc++) db[oc] += dOutMat[i * outC + oc];
        var dCols = new float[m * kk];
        Backend.Current.GemmTransposeB(dOutMat, weight, dCols, m, kk, outC);
        var dx = new float[x.Length];
        Each((from, to) => { if (to >= 0) dx[to] += dCols[from]; });
        return (y, dx, dw, db);
    }
}
