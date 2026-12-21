// Pair-HMM parameters. All values were estimated for this tool by Baum-Welch
// (expectation-maximisation over local alignments) on same-family sequence pairs
// of the supplied development set, starting from an identity-only matrix.
// No published substitution matrix was used. Order: ARNDCQEGHILKMFPSTWYV.
// Written by fit/estimate_params.cpp.
#pragma once
namespace kt {
constexpr float kGapOpen = 0.01914f;    // P(match -> gap), per gap direction
constexpr float kGapExtend = 0.64501f;  // P(gap -> gap)
constexpr float kBackground[20] = {
    0.07966f, 0.04927f, 0.04366f, 0.05565f, 0.02612f, 0.03698f, 0.06582f, 0.07336f, 0.02435f, 0.05751f,
    0.09341f, 0.06147f, 0.02275f, 0.04028f, 0.04292f, 0.06196f, 0.05308f, 0.01140f, 0.03231f, 0.06805f};
// Natural-log odds ln(P(a,b) / (p(a) p(b))); symmetric, lower triangle.
constexpr float kLogOdds[210] = {
    1.23f,
    -0.39f, 1.65f,
    -0.52f, -0.15f, 1.71f,
    -0.41f, -0.37f, 0.68f, 1.71f,
    -0.53f, -1.64f, -1.12f, -1.95f, 3.28f,
    -0.18f, 0.35f, 0.16f, 0.04f, -2.03f, 1.48f,
    -0.21f, 0.19f, -0.03f, 0.56f, -2.40f, 0.66f, 1.39f,
    -0.02f, -0.72f, 0.01f, -0.22f, -1.14f, -0.68f, -0.51f, 1.95f,
    -0.61f, 0.20f, 0.27f, -0.10f, -1.69f, 0.20f, -0.14f, -0.56f, 2.50f,
    -0.46f, -0.89f, -1.48f, -1.64f, -1.22f, -0.85f, -1.20f, -1.77f, -1.06f, 1.48f,
    -0.41f, -0.70f, -1.23f, -1.43f, -1.14f, -0.79f, -1.20f, -1.58f, -1.06f, 0.80f, 1.40f,
    -0.29f, 0.70f, 0.13f, -0.07f, -1.52f, 0.53f, 0.34f, -0.66f, -0.17f, -1.09f, -1.00f, 1.35f,
    -0.09f, -0.39f, -0.89f, -1.18f, -0.83f, -0.21f, -0.80f, -1.28f, -0.65f, 0.47f, 0.68f, -0.57f, 2.12f,
    -0.79f, -1.02f, -1.07f, -1.46f, -1.13f, -1.10f, -1.47f, -1.44f, -0.17f, 0.15f, 0.33f, -1.24f, 0.39f, 2.17f,
    -0.20f, -0.39f, -0.38f, -0.23f, -1.70f, -0.43f, -0.24f, -0.71f, -0.64f, -1.05f, -1.18f, -0.20f, -1.23f, -1.21f, 2.33f,
    0.29f, -0.18f, 0.19f, 0.05f, -0.76f, -0.09f, -0.07f, -0.10f, -0.30f, -1.07f, -1.00f, -0.05f, -0.67f, -0.94f, 0.05f, 1.21f,
    0.05f, -0.34f, 0.02f, -0.19f, -0.95f, -0.03f, -0.15f, -0.64f, -0.37f, -0.43f, -0.65f, 0.05f, -0.22f, -1.01f, -0.49f, 0.59f, 1.46f,
    -0.72f, -0.42f, -1.06f, -1.13f, -1.72f, -1.04f, -1.01f, -1.28f, -0.33f, -0.58f, -0.41f, -1.18f, -0.33f, 0.71f, -1.34f, -0.74f, -1.29f, 3.60f,
    -0.55f, -0.32f, -0.45f, -1.00f, -0.90f, -0.64f, -0.97f, -1.07f, 0.43f, -0.35f, -0.23f, -0.78f, -0.22f, 1.17f, -1.02f, -0.67f, -0.55f, 1.10f, 2.22f,
    -0.02f, -0.60f, -1.22f, -1.45f, -0.79f, -0.70f, -0.87f, -1.46f, -0.78f, 0.98f, 0.38f, -0.64f, 0.08f, -0.16f, -0.95f, -0.58f, -0.14f, -0.59f, -0.28f, 1.39f,
};
}  // namespace kt
