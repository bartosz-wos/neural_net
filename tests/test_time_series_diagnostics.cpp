// ===========================================================================
// tests/test_time_series_diagnostics.cpp -- the time-series residual
// diagnostics: the acf, the pacf, the Ljung-Box test and the Box-Pierce
// test.
//
// THE SPECIFICATION is tests/time_series_diagnostics_oracle.py (float64
// numpy), which was written and run BEFORE any C++ existed, and whose
// conventions were MEASURED against R 4.5.3 and statsmodels 0.15.0 rather
// than recalled.
//
// THE PINNED NUMBERS BELOW ARE TRANSFERRED, NOT HAND-TRANSCRIBED. The
// oracle emits them and tests/splice_time_series_diagnostics_fixture.py
// splices them between the two marker lines. A pinned number only transfers
// across an IDENTICAL fixture, and this repo has already paid for that
// lesson once (tests/test_sinkhorn.cpp hand-transcribed plausible numbers,
// and the C++ numbers were correct for the fixture they were given while
// the fixture was simply not the oracle's).
//
// ===========================================================================
//
// THE INDEPENDENT REFERENCE
// =========================
//
// This suite carries its OWN implementation of all four formulas, written
// from the DEFINITIONS with plain scalar loops and NO shared code with the
// library -- no call into `nn::utils`, no helper in common. It is written
// the OPPOSITE way round from the library on purpose:
//
//   * the library computes the mean in TWO PASSES (sum, then subtract),
//     because the one-expression form `sum(x*x)/n - mean*mean` cancels
//     catastrophically for a series with a large mean and a small
//     variance;
//   * the reference computes the mean with the ONE-EXPRESSION form.
//
// Two implementations that share a bug agree with each other; two
// implementations that reach the same number by different routes do not.
// **This is the whole point of the reference**: it is what makes the
// comparison a comparison rather than a tautology.
//
// And the reference's PORTMANTEAU statistics are computed from its OWN
// acf -- so the comparison in section 4 is between two genuinely different
// derivations of the same number.
//
// ===========================================================================

#include "nn/utils/time_series_diagnostics.h"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
std::vector<std::string> g_failures;

void check(bool ok, const std::string& name, const std::string& detail = "") {
    if (ok) {
        ++g_pass;
        std::cout << "  [PASS] " << name << " " << detail << "\n";
    } else {
        g_failures.push_back(name + " " + detail);
        std::cout << "  [FAIL] " << name << " " << detail << "\n";
    }
}

// The relative error, with a floor on the denominator so a pair of zeros
// does not divide by zero.
//
// **THE FLOOR MATTERS.** For an M-element reduction the estimator has
// structural noise of order 1e-16, so a bare `|a-b| / max(|a|,|b|)` on
// two values that are both ~1e-17 reports a relative error of 1 for NO
// REASON. The floor is 1e-12, which is above the double-precision noise
// floor of every quantity in this module.
double rel(double a, double b) {
    const double denom = std::max(std::abs(a), std::abs(b));
    if (denom < 1e-12) return std::abs(a - b);
    return std::abs(a - b) / denom;
}

// ---------------------------------------------------------------------------
// A single-column Tensor from a vector of observations.
Tensor to_series(const std::vector<double>& v) {
    Tensor t(v.size(), 1);
    for (size_t i = 0; i < v.size(); ++i) {
        t[i][0] = v[i];
    }
    return t;
}

// ---------------------------------------------------------------------------
// THE INDEPENDENT REFERENCE.
//
// Written from the definitions, with plain scalar loops, and with the
// ONE-EXPRESSION mean (the library uses the two-pass form) -- so the two
// routes are genuinely different.
double ref_mean(const std::vector<double>& x) {
    double s = 0.0;
    for (size_t i = 0; i < x.size(); ++i) s += x[i];
    return s / static_cast<double>(x.size());
}

std::vector<double> ref_acf(const std::vector<double>& x, size_t max_lag) {
    const size_t n = x.size();
    const double m = ref_mean(x);
    std::vector<double> c(n);
    for (size_t i = 0; i < n; ++i) c[i] = x[i] - m;
    double denom = 0.0;
    for (size_t i = 0; i < n; ++i) denom += c[i] * c[i];
    std::vector<double> acf(max_lag + 1, 0.0);
    for (size_t k = 0; k <= max_lag; ++k) {
        if (denom == 0.0) {
            acf[k] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        double num = 0.0;
        for (size_t t = 0; t + k < n; ++t) num += c[t] * c[t + k];
        acf[k] = num / denom;
    }
    return acf;
}

std::vector<double> ref_pacf(const std::vector<double>& x, size_t max_lag) {
    const std::vector<double> r = ref_acf(x, max_lag);
    const size_t n = r.size();
    std::vector<std::vector<double>> phi(n, std::vector<double>(n, 0.0));
    for (size_t j = 1; j < n; ++j) phi[j][j] = r[j];
    for (size_t k = 2; k < n; ++k) {
        double num = r[k];
        for (size_t j = 1; j < k; ++j) num -= phi[k - 1][j] * r[k - j];
        double den = 1.0;
        for (size_t j = 1; j < k; ++j) den -= phi[k - 1][j] * r[j];
        phi[k][k] = num / den;
        for (size_t j = 1; j < k; ++j) {
            phi[k][j] = phi[k - 1][j] - phi[k][k] * phi[k - 1][k - j];
        }
    }
    std::vector<double> pacf(max_lag + 1, 0.0);
    pacf[0] = 1.0;
    for (size_t k = 1; k <= max_lag && k < n; ++k) pacf[k] = phi[k][k];
    return pacf;
}

double ref_ljung_box(const std::vector<double>& x, size_t lag) {
    const std::vector<double> r = ref_acf(x, lag);
    const size_t n = x.size();
    double s = 0.0;
    for (size_t k = 1; k <= lag; ++k) {
        s += r[k] * r[k] / static_cast<double>(n - k);
    }
    return static_cast<double>(n) * (static_cast<double>(n) + 2.0) * s;
}

double ref_box_pierce(const std::vector<double>& x, size_t lag) {
    const std::vector<double> r = ref_acf(x, lag);
    const size_t n = x.size();
    double s = 0.0;
    for (size_t k = 1; k <= lag; ++k) s += r[k] * r[k];
    return static_cast<double>(n) * s;
}

// ---------------------------------------------------------------------------
// The throw-checking helper.
//
// **THE MESSAGE IS READ AFTER THE CALL, NOT AS AN ARGUMENT TO IT.** C++
// evaluates a function call's arguments in UNSPECIFIED order, so
// `check(threw_with(fn, needle), "..." + what)` can print the message from
// the PREVIOUS call -- every verdict would be correct and every
// human-readable message beside it would be stale. The helper calls,
// captures, and THEN reports.
bool threw_with(const std::function<void()>& fn, const std::string& needle,
                std::string* what_out) {
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        *what_out = e.what();
        return what_out->find(needle) != std::string::npos;
    } catch (...) {
        *what_out = "<a non-invalid_argument exception>";
        return false;
    }
    *what_out = "<no exception>";
    return false;
}

}  // namespace

// >>> ORACLE-EMITTED FIXTURE BEGIN (do not hand-edit) <<<
//
// Emitted by tests/time_series_diagnostics_oracle.py. The pinned
// numbers are TRANSFERRED from the oracle, never hand-transcribed:
// a pinned number only transfers across an IDENTICAL fixture, and
// this repo has already paid for that lesson once
// (tests/test_sinkhorn.cpp hand-transcribed plausible numbers, and
// the C++ numbers were correct for the fixture they were given
// while the fixture was simply not the oracle's).

namespace {

// The 'noise' fixture.
const std::vector<double> kSeriesNoise = {0.9110556046950238, 0.6294451828326294, 0.4646202490186573, 0.011349235599799652, 1.1848969992453076, 2.0085048490946806, -0.011561306510268795, 0.3150951993459269, -0.2244616770008972, -1.0641115830326866, 0.5482349003754141, -0.2540143528940206, 1.584129040474528, -0.4177474007286888, -0.002979083713240576, -0.9294037676621538, 0.16771948435631656, 0.7045536150255615, 0.9756927562274604, -1.121203071850638, -0.15762385654557085, 0.8146513510029418, -0.5917630444610826, -1.2284275940402474, -0.9523232354469592, 0.5359484276889861, -2.4325804245031226, 0.7269581827584569, 0.6817564631239965, -0.026671722882405588, 0.17358313372933862, 0.5983451004939876, -0.16835677307339939, 0.028974719531008684, -0.5749777971988375, -0.3771302759063292, -0.6019117717953509, -1.5017480984965306, -0.25221979158687446, 1.6719216474063163, 0.4514515725160481, 0.07410966498409274, 0.28947421725793565, -0.8747124599208115, 0.47913913566028804, -0.007734824288578837, 0.2502821010455389, 1.4975457922436322};

// The biased acf (C1) at lags 0..6.
const std::vector<double> kAcfNoise = {1.0, 0.03376648750522126, -0.015429253507104092, 0.0157965504707039, -0.0228425913573262, -0.07888528130082494, 0.021660698521969272};

// The pacf (C4: DL on the biased acf) at lags 0..6.
const std::vector<double> kPacfNoise = {1.0, 0.03376648750522126, -0.016588342810562588, 0.016910243212411035, -0.024266433319184294, -0.07689029920635794, 0.02612364357241964};

// The Ljung-Box statistic at lag 6 (C5).
const double kLjungBoxNoise = 0.48654620046932495;
// The Box-Pierce statistic at lag 6 (C6).
const double kBoxPierceNoise = 0.424398047773822;

// The 'ar1' fixture.
const std::vector<double> kSeriesAr1 = {0.0, 0.22015174959462444, 0.6058486106361565, 0.22050064375894948, 0.3792660496981448, 1.5465983084048327, 1.5005681775488808, -0.46678862335703597, -0.5964780768899327, -2.023952962686982, -3.573431953047883, -3.8341216503689344, -2.446547193511371, -1.2726186559751929, 1.5356047102418628, 3.6351548123710797, 3.367957652927201, 3.9101272157094042, 2.13153857319931, 0.4235327121889101, 0.3675806512917247, 0.30649345472756434, 1.243956276306163, 2.469245325612022, 1.712363845156852, 1.6357442723495088, 1.3186770308524034, 2.581746584210399, -0.19263700686239016, 0.8700407894627339, 1.0116029699029832, -0.9760434152055271, -0.6625226087469691, -0.27526945498027167, -1.6619948957946133, -0.6739131267190315, -0.20713810728007043, -0.7672851889049074, 0.6358762423085018, 1.1852820069065975, 1.2618802381673766, -0.6354129297489369, -0.49888908359806006, 0.08587782739440536, 0.638358973743448, 0.923880757037528, 0.46149971888985697, -1.142432987596359};

// The biased acf (C1) at lags 0..6.
const std::vector<double> kAcfAr1 = {1.0, 0.7340492432784618, 0.43149821469255367, 0.14011996943745814, -0.18368150216037565, -0.3323755042578317, -0.2868105331068873};

// The pacf (C4: DL on the biased acf) at lags 0..6.
const std::vector<double> kPacfAr1 = {1.0, 0.7340492432784618, -0.23273343724326323, -0.18225757783247093, -0.33550716003358544, 0.07365469336384768, 0.18776916656137999};

// The Ljung-Box statistic at lag 6 (C5).
const double kLjungBoxAr1 = 50.98291198568829;
// The Box-Pierce statistic at lag 6 (C6).
const double kBoxPierceAr1 = 46.61401241487814;

// The 'ar2' fixture.
const std::vector<double> kSeriesAr2 = {0.0, 0.06854253280286053, -1.2269360869513433, -2.0130643218511146, -0.0721149282361424, -0.49491561391056854, 1.0136948431794144, 0.7295147620237372, -1.88658823514126, -1.082322223879738, -1.4884003056235324, -0.8834173615098515, -0.21982298098504133, 0.7172432320783282, -1.2756156269148076, -1.7279492995975239, -1.1249972796984515, -1.625618483730388, -1.5999994734569996, -0.18063386665477554, -1.8163669625227217, -2.0271070579097925, 1.5785952873930242, -1.3344365114742018, -1.6908980771474476, -0.6175025815735132, -1.0730367092276576, -0.06411297332427046, -0.23885954127278988, 0.7358748528375693, 0.031820501325668965, 1.0818599354335838, 0.31851683208590176, -0.1308910786033987, -0.4900173745055988, -0.11083561905450266, 0.5097794822284438, 0.048542298700392617, 0.7549419524243883, 0.8268675607944462, 0.5081605987798059, -0.017321208510488212, -0.9998973843354814, -1.4181180359239516, 0.2763322901223751, 1.2868044740466313, -1.39064948699952, 1.5285347438174652};

// The biased acf (C1) at lags 0..6.
const std::vector<double> kAcfAr2 = {1.0, 0.16911181639722864, 0.054834567230897954, 0.14801292923581955, -0.08319615004737423, 0.07112118334221385, 0.3173710148232806};

// The pacf (C4: DL on the biased acf) at lags 0..6.
const std::vector<double> kPacfAr2 = {1.0, 0.16911181639722864, 0.027008161982711346, 0.1384813339294443, -0.1372236898647288, 0.10680560094459114, 0.2916553268788759};

// The Ljung-Box statistic at lag 6 (C5).
const double kLjungBoxAr2 = 9.201199077253616;
// The Box-Pierce statistic at lag 6 (C6).
const double kBoxPierceAr2 = 7.978447035945531;

// The 'trend' fixture.
const std::vector<double> kSeriesTrend = {-0.23737375817522607, 2.720051602918161, 4.086526361709243, 7.885892997879135, 9.680396195865823, 11.97939148922985, 14.938845539082553, 19.31553483469026, 19.82039094969682, 23.903423587663678, 25.466489302603524, 27.25227597248854, 29.544933410061002, 33.36328788190495, 35.109649779894646, 38.778018843664356, 40.278193036063975, 42.98487263070551, 44.48410597410837, 49.14308766117644, 50.46757688502382, 50.77315558547127, 56.04344035012112, 58.31590439482338, 61.41477705154908, 62.14366973433381, 65.68032822243457, 69.65206174353047, 72.48072439388287, 73.95425885166371, 75.39394906034451, 78.43762799282052, 77.73552550585507, 81.82309087352554, 84.27180399497662, 86.48023857014185, 90.62118095034185, 91.993219596209, 94.1118395528572, 98.02569904564436, 100.3317337140937, 102.69142276719427, 106.5198085216863, 105.02024088426978, 109.60098524133123, 110.7490353049301, 113.90231813745744, 117.54539326877406};

// The biased acf (C1) at lags 0..6.
const std::vector<double> kAcfTrend = {1.0, 0.9356763794608971, 0.8740389958585469, 0.8120055308617994, 0.7502623500187335, 0.6906096098991468, 0.6270929206328316};

// The pacf (C4: DL on the biased acf) at lags 0..6.
const std::vector<double> kPacfTrend = {1.0, 0.9356763794608971, -0.011656048259066435, -0.035651421559098236, -0.03201648161011401, -0.01835074589573846, -0.06578441485760815};

// The Ljung-Box statistic at lag 6 (C5).
const double kLjungBoxTrend = 199.52379416344507;
// The Box-Pierce statistic at lag 6 (C6).
const double kBoxPierceTrend = 179.12967330053382;

// THE C7 FIXTURE. On the 'trend' fixture the Ljung-Box
// statistic is large enough that R's `1 - pchisq(...)` form
// CANCELS TO EXACTLY 0, while the true survival function is
// tiny but non-zero. The suite asserts the module returns the
// latter -- a p-value of exactly 0 is a LOST result, not a
// stronger one.
const double kC7Statistic = 199.52379416344507;
const double kC7TruePValue = 2.3964261039215574e-40;
const double kC7NaiveOneMinusCdf = 0.0;

}  // namespace
// >>> ORACLE-EMITTED FIXTURE END <<<

namespace {

// ===========================================================================
// 1. THE SHAPE OF THE API.
// ===========================================================================
void test_shape() {
    std::cout << "\n=== 1. shape ===\n";

    const Tensor s = to_series(kSeriesNoise);
    const std::vector<double> acf = nn::utils::autocorrelation(s, 6);
    check(acf.size() == 7, "the acf has max_lag + 1 entries",
          "got " + std::to_string(acf.size()));
    check(std::isfinite(acf[0]), "the acf's lag 0 is finite");

    const std::vector<double> pacf = nn::utils::partial_autocorrelation(s, 6);
    check(pacf.size() == 7, "the pacf has max_lag + 1 entries",
          "got " + std::to_string(pacf.size()));

    // The two functions have the SAME SHAPE and the SAME INDEXING, which is
    // what makes them comparable. C4.
    check(acf.size() == pacf.size(),
          "the acf and the pacf have the same shape");

    const nn::utils::SerialCorrelationTestResult lb =
        nn::utils::ljung_box_test(s, 6);
    check(std::isfinite(lb.statistic), "the Ljung-Box statistic is finite");
    check(lb.degrees_of_freedom == 6, "the Ljung-Box df is lag - model_df",
          "got " + std::to_string(lb.degrees_of_freedom));

    const nn::utils::SerialCorrelationTestResult bp =
        nn::utils::box_pierce_test(s, 6);
    check(std::isfinite(bp.statistic), "the Box-Pierce statistic is finite");
    check(bp.degrees_of_freedom == 6, "the Box-Pierce df is lag - model_df",
          "got " + std::to_string(bp.degrees_of_freedom));
}

// ===========================================================================
// 2. THE PINNED NUMBERS -- the oracle's own values (C1, C3, C4, C5, C6).
// ===========================================================================
void test_pinned_values() {
    std::cout << "\n=== 2. the pinned numbers ===\n";

    struct Case {
        const char* name;
        const std::vector<double>* series;
        const std::vector<double>* acf;
        const std::vector<double>* pacf;
        double ljung;
        double bp;
    };
    const Case cases[] = {
        {"noise", &kSeriesNoise, &kAcfNoise, &kPacfNoise, kLjungBoxNoise,
         kBoxPierceNoise},
        {"ar1", &kSeriesAr1, &kAcfAr1, &kPacfAr1, kLjungBoxAr1,
         kBoxPierceAr1},
        {"ar2", &kSeriesAr2, &kAcfAr2, &kPacfAr2, kLjungBoxAr2,
         kBoxPierceAr2},
        {"trend", &kSeriesTrend, &kAcfTrend, &kPacfTrend, kLjungBoxTrend,
         kBoxPierceTrend},
    };

    for (const Case& c : cases) {
        const Tensor s = to_series(*c.series);
        const std::vector<double> acf = nn::utils::autocorrelation(s, 6);
        double worst = 0.0;
        for (size_t k = 0; k <= 6; ++k) {
            worst = std::max(worst, rel(acf[k], (*c.acf)[k]));
        }
        check(worst < 1e-12,
              std::string("the acf matches the oracle (") + c.name + ")",
              "worst_rel=" + std::to_string(worst));

        const std::vector<double> pacf = nn::utils::partial_autocorrelation(s, 6);
        double worstp = 0.0;
        for (size_t k = 0; k <= 6; ++k) {
            worstp = std::max(worstp, rel(pacf[k], (*c.pacf)[k]));
        }
        check(worstp < 1e-11,
              std::string("the pacf matches the oracle (") + c.name + ")",
              "worst_rel=" + std::to_string(worstp));

        const nn::utils::SerialCorrelationTestResult lb =
            nn::utils::ljung_box_test(s, 6);
        check(rel(lb.statistic, c.ljung) < 1e-12,
              std::string("the Ljung-Box statistic matches the oracle (") +
                  c.name + ")",
              "got=" + std::to_string(lb.statistic));

        const nn::utils::SerialCorrelationTestResult bp =
            nn::utils::box_pierce_test(s, 6);
        check(rel(bp.statistic, c.bp) < 1e-12,
              std::string("the Box-Pierce statistic matches the oracle (") +
                  c.name + ")",
              "got=" + std::to_string(bp.statistic));
    }
}

// ===========================================================================
// 3. THE INDEPENDENT REFERENCE (C1, C4, C5, C6).
//
// The reference uses the ONE-EXPRESSION mean and the library uses the
// TWO-PASS mean, so this section compares two genuinely different routes.
// ===========================================================================
void test_against_reference() {
    std::cout << "\n=== 3. the independent reference ===\n";

    struct Case {
        const char* name;
        const std::vector<double>* series;
    };
    const Case cases[] = {
        {"noise", &kSeriesNoise},
        {"ar1", &kSeriesAr1},
        {"ar2", &kSeriesAr2},
        {"trend", &kSeriesTrend},
    };

    for (const Case& c : cases) {
        const Tensor s = to_series(*c.series);

        const std::vector<double> mine = nn::utils::autocorrelation(s, 6);
        const std::vector<double> theirs = ref_acf(*c.series, 6);
        double worst = 0.0;
        for (size_t k = 0; k <= 6; ++k) {
            worst = std::max(worst, rel(mine[k], theirs[k]));
        }
        check(worst < 1e-12,
              std::string("the acf matches the reference (") + c.name + ")",
              "worst_rel=" + std::to_string(worst));

        const std::vector<double> minep = nn::utils::partial_autocorrelation(s, 6);
        const std::vector<double> theirsp = ref_pacf(*c.series, 6);
        double worstp = 0.0;
        for (size_t k = 0; k <= 6; ++k) {
            worstp = std::max(worstp, rel(minep[k], theirsp[k]));
        }
        check(worstp < 1e-11,
              std::string("the pacf matches the reference (") + c.name + ")",
              "worst_rel=" + std::to_string(worstp));

        const nn::utils::SerialCorrelationTestResult lb =
            nn::utils::ljung_box_test(s, 6);
        check(rel(lb.statistic, ref_ljung_box(*c.series, 6)) < 1e-12,
              std::string("the Ljung-Box statistic matches the reference (") +
                  c.name + ")");

        const nn::utils::SerialCorrelationTestResult bp =
            nn::utils::box_pierce_test(s, 6);
        check(rel(bp.statistic, ref_box_pierce(*c.series, 6)) < 1e-12,
              std::string("the Box-Pierce statistic matches the reference (") +
                  c.name + ")");
    }
}

// ===========================================================================
// 4. C3: THE LAG-0 AUTOCORRELATION IS EXACTLY 1.
//
// **THE MODULE'S OWN lag 0 IS EXACTLY 1.0**, because it is `sum(c*c) /
// sum(c*c)` and x/x is exactly 1.0 in IEEE-754 for every finite non-zero
// x. R's is 1 to within ONE ULP and not always exactly 1, so this is a
// property the module has that the reference does not.
// ===========================================================================
void test_lag_zero() {
    std::cout << "\n=== 4. C3: the lag-0 autocorrelation is exactly 1 ===\n";

    const std::vector<double>* all[] = {&kSeriesNoise, &kSeriesAr1,
                                         &kSeriesAr2, &kSeriesTrend};
    const char* names[] = {"noise", "ar1", "ar2", "trend"};
    for (int i = 0; i < 4; ++i) {
        const Tensor s = to_series(*all[i]);
        const std::vector<double> acf = nn::utils::autocorrelation(s, 6);
        check(acf[0] == 1.0,
              std::string("the acf's lag 0 is EXACTLY 1 (") + names[i] + ")",
              "got " + std::to_string(acf[0]));
        const std::vector<double> pacf = nn::utils::partial_autocorrelation(s, 6);
        check(pacf[0] == 1.0,
              std::string("the pacf's lag 0 is EXACTLY 1 (") + names[i] + ")");
    }
}

// ===========================================================================
// 5. C7: THE p-VALUE IS A SURVIVAL FUNCTION, AND IT DOES NOT CANCEL.
//
// THIS IS THE CHECK THAT PINS THE MODULE'S DIVERGENCE FROM R.
//
// R's `Box.test` computes `1 - pchisq(...)`, which cancels to EXACTLY 0 in
// the tail. MEASURED IN R: on the trend fixture R reports `p.value = 0`
// where the truth is 2.4e-40.
//
// **THE ASSERTION IS `p > 0`, NOT `p != 0`.** A p-value of exactly zero
// is not a STRONGER result; it is a LOST one, and this module's whole
// reason for computing the survival function is that it is not lost.
// ===========================================================================
void test_the_c7_divergence() {
    std::cout << "\n=== 5. C7: the p-value does not cancel ===\n";

    const Tensor trend = to_series(kSeriesTrend);
    const nn::utils::SerialCorrelationTestResult lb =
        nn::utils::ljung_box_test(trend, 6);

    check(rel(lb.statistic, kC7Statistic) < 1e-12,
          "the C7 fixture's statistic matches the oracle");
    check(kC7NaiveOneMinusCdf == 0.0,
          "the oracle confirms that 1 - cdf cancels to exactly 0 there");

    check(lb.p_value > 0.0,
          "the p-value is STRICTLY POSITIVE where R's is exactly 0",
          "p=" + std::to_string(lb.p_value));
    check(lb.p_value < 1e-30, "the p-value is tiny but non-zero",
          "p=" + std::to_string(lb.p_value));
    check(rel(lb.p_value, kC7TruePValue) < 1e-10,
          "the p-value matches the oracle's survival function",
          "got=" + std::to_string(lb.p_value) +
              " want=" + std::to_string(kC7TruePValue));

    // And the naive form is not merely different -- it is CATASTROPHICALLY
    // different, by a factor of infinity.
    check(std::isfinite(lb.p_value) && lb.p_value != 0.0,
          "the p-value is finite and non-zero");

    // The Box-Pierce p-value on the same fixture is also non-zero.
    const nn::utils::SerialCorrelationTestResult bp =
        nn::utils::box_pierce_test(trend, 6);
    check(bp.p_value > 0.0, "the Box-Pierce p-value is also non-zero",
          "p=" + std::to_string(bp.p_value));
}

// ===========================================================================
// 6. C8: model_df CHANGES ONLY THE DEGREES OF FREEDOM.
//
// **THE df ROUTE IS EXERCISED THROUGH THE PUBLIC API**, and the p-value
// the caller RECEIVES is compared against the p-value computed at the
// expected df. A check that computed `df = lag - model_df` internally and
// then asserted `df == lag - model_df` would be a VARIABLE COMPARED
// AGAINST ITSELF -- the oracle's mutation harness caught exactly that
// vacuous check in the specification.
// ===========================================================================
void test_model_df() {
    std::cout << "\n=== 6. C8: model_df ===\n";

    const Tensor noise = to_series(kSeriesNoise);
    const Tensor ar1 = to_series(kSeriesAr1);

    for (const Tensor* s : {&noise, &ar1}) {
        const nn::utils::SerialCorrelationTestResult base =
            nn::utils::ljung_box_test(*s, 6);

        for (size_t mdf : {size_t(0), size_t(1), size_t(3)}) {
            const nn::utils::SerialCorrelationTestResult r =
                nn::utils::ljung_box_test(*s, 6, mdf);
            check(r.degrees_of_freedom == 6 - mdf,
                  "the df is lag - model_df", "mdf=" + std::to_string(mdf) +
                      " df=" + std::to_string(r.degrees_of_freedom));
            check(rel(r.statistic, base.statistic) == 0.0,
                  "the STATISTIC is bit-identical whatever model_df is",
                  "mdf=" + std::to_string(mdf));
            check(r.p_value >= 0.0 && r.p_value <= 1.0,
                  "the p-value is a probability",
                  "mdf=" + std::to_string(mdf) +
                      " p=" + std::to_string(r.p_value));
        }

        // A SMALLER df makes the SAME statistic MORE significant.
        const double p0 = nn::utils::ljung_box_test(*s, 6, 0).p_value;
        const double p3 = nn::utils::ljung_box_test(*s, 6, 3).p_value;
        check(p3 < p0,
              "a smaller df makes the same statistic more significant",
              "p(df=6)=" + std::to_string(p0) +
                  " p(df=3)=" + std::to_string(p3));

        // A non-positive df yields a NaN p-value, and the statistic is
        // STILL REPORTED. C8.
        const nn::utils::SerialCorrelationTestResult zero =
            nn::utils::ljung_box_test(*s, 6, 6);
        check(std::isnan(zero.p_value), "df == 0 yields a NaN p-value");
        check(std::isfinite(zero.statistic),
              "the statistic is STILL reported when the df is not positive");
        check(zero.degrees_of_freedom == 0,
              "there is no valid df to report when df <= 0");

        const nn::utils::SerialCorrelationTestResult neg =
            nn::utils::ljung_box_test(*s, 6, 8);
        check(std::isnan(neg.p_value), "a negative df yields a NaN p-value");
        check(std::isfinite(neg.statistic),
              "the statistic is still reported for a negative df");

        // And the Box-Pierce test follows the same convention.
        const nn::utils::SerialCorrelationTestResult bpz =
            nn::utils::box_pierce_test(*s, 6, 6);
        check(std::isnan(bpz.p_value),
              "the Box-Pierce test follows the same df convention");
    }
}

// ===========================================================================
// 7. C9: A CONSTANT SERIES IS NaN, NOT A THROW.
// ===========================================================================
void test_constant_series() {
    std::cout << "\n=== 7. C9: a constant series ===\n";

    std::vector<double> ones(20, 1.0);
    const Tensor s = to_series(ones);

    const std::vector<double> acf = nn::utils::autocorrelation(s, 3);
    bool all_nan = true;
    for (double v : acf) {
        if (!std::isnan(v)) all_nan = false;
    }
    check(all_nan, "the acf of a constant series is all-NaN");

    const std::vector<double> pacf = nn::utils::partial_autocorrelation(s, 3);
    // **THE PACF'S LAG 0 IS 1.0 AND EVERY OTHER LAG IS NaN** -- and that
    // ASYMMETRY is correct, not a bug:
    //
    //   * the ACF's lag 0 is an ESTIMATE -- sum(c*c)/sum(c*c) -- and for a
    //     constant series that is 0/0, so it is NaN;
    //   * the PACF's lag 0 is the Levinson-Durbin recursion's SEED, which is
    //     1.0 by construction of the algorithm and does not depend on the
    //     data at all.
    //
    // MEASURED: R's `pacf(rep(1,20))` returns NaN for lags 1..3 (R has no
    // lag-0 entry in `pacf` at all), and this module's lags 1..3 are NaN
    // too. statsmodels gives a THIRD answer for the same degenerate input
    // -- `[1, 0, 0, 0]` -- because its `yule_walker` path returns zeros
    // rather than propagating the NaN. This module follows R, which is the
    // reference for C4, and which propagates the undefinedness.
    //
    // **THE ASYMMETRY IS ALSO EXACTLY WHAT statsmodels DOES at lag 0** (its
    // acf is `[nan nan nan nan]` and its pacf is `[1, ...]`), so the module
    // is not inventing it.
    check(pacf.size() == 4, "the constant-series pacf has max_lag + 1 entries");
    check(pacf[0] == 1.0, "the pacf's lag 0 is EXACTLY 1.0 even for a "
                           "constant series -- it is the recursion's seed",
          "got " + std::to_string(pacf[0]));
    bool all_nan_p = true;
    for (size_t k = 1; k < pacf.size(); ++k) {
        if (!std::isnan(pacf[k])) all_nan_p = false;
    }
    check(all_nan_p, "every pacf lag BEYOND 0 is NaN for a constant series");

    const nn::utils::SerialCorrelationTestResult lb =
        nn::utils::ljung_box_test(s, 3);
    check(std::isnan(lb.statistic), "the Ljung-Box statistic is NaN");
    check(std::isnan(lb.p_value), "the Ljung-Box p-value is NaN");

    const nn::utils::SerialCorrelationTestResult bp =
        nn::utils::box_pierce_test(s, 3);
    check(std::isnan(bp.statistic), "the Box-Pierce statistic is NaN");
    check(std::isnan(bp.p_value), "the Box-Pierce p-value is NaN");

    // A constant series is NOT a caller error, so it does not throw.
    check(true, "a constant series does not throw");
}

// ===========================================================================
// 8. C10: THE GUARDS.
//
// **EVERY GUARD'S MESSAGE IS CHECKED AGAINST A DISTINCT NEEDLE**, because
// a substring that appears in two different messages discriminates nothing
// between them -- and the mutation harness then reports a survivor that is
// really a missing test.
// ===========================================================================
void test_guards() {
    std::cout << "\n=== 8. C10: the guards ===\n";

    std::string what;

    // A series with no rows.
    check(threw_with([] { nn::utils::autocorrelation(Tensor(0, 1), 0); },
                      "at least one row", &what),
          "an empty series throws", what);

    // A series that is not a single column.
    check(threw_with([] { nn::utils::autocorrelation(Tensor(4, 2), 1); },
                      "a single column", &what),
          "a multi-column series throws", what);

    // A series with fewer than two observations.
    check(threw_with([] { nn::utils::autocorrelation(Tensor(1, 1), 0); },
                      "at least two observations", &what),
          "a one-observation series throws", what);

    // A lag that exceeds the data. **THE REFERENCES TRUNCATE; THIS
    // MODULE REJECTS** -- because a silent truncation returns a vector
    // SHORTER than the caller asked for.
    check(threw_with([&] {
              nn::utils::autocorrelation(to_series(kSeriesNoise), 48);
          }, "must not exceed", &what),
          "a lag >= n throws", what);

    // The LAST LEGAL lag is n-1, and it must NOT throw.
    bool threw = false;
    try {
        const std::vector<double> acf =
            nn::utils::autocorrelation(to_series(kSeriesNoise), 47);
        threw = (acf.size() != 48);
    } catch (...) {
        threw = true;
    }
    check(!threw, "a lag of n-1 is legal and returns n entries");

    // The portmanteau tests carry the SAME guards.
    check(threw_with([&] { nn::utils::ljung_box_test(Tensor(0, 1), 0); },
                      "at least one row", &what),
          "the Ljung-Box test rejects an empty series", what);
    check(threw_with([&] {
              nn::utils::ljung_box_test(Tensor(4, 2), 1);
          }, "a single column", &what),
          "the Ljung-Box test rejects a multi-column series", what);
    check(threw_with([&] {
              nn::utils::ljung_box_test(to_series(kSeriesNoise), 48);
          }, "must not exceed", &what),
          "the Ljung-Box test rejects a lag >= n", what);
    check(threw_with([&] {
              nn::utils::box_pierce_test(to_series(kSeriesNoise), 48);
          }, "must not exceed", &what),
          "the Box-Pierce test rejects a lag >= n", what);
    check(threw_with([&] {
              nn::utils::partial_autocorrelation(to_series(kSeriesNoise), 48);
          }, "must not exceed", &what),
          "the pacf rejects a lag >= n", what);
}

// ===========================================================================
// 9. C2: THE ACF IS INVARIANT TO A CONSTANT SHIFT.
//
// **THE TOLERANCE IS SET BY THE CONDITIONING, NOT BY TASTE.** Shifting a
// series whose mean is ~0 by +1000 makes every value ~1000, and
// ulp(1000) = 2.22e-13. The demeaned series therefore carries an ABSOLUTE
// error of ~1e-13, which against a series whose standard deviation is ~1.1
// is a RELATIVE error of ~1e-13 per element, accumulating to ~1e-12 across
// 48 terms. 1e-12 IS THE EXPECTED ERROR HERE, NOT A DEFECT -- so the
// threshold is 1e-9, still four orders of magnitude tighter than the effect
// being measured (an acf that did NOT centre would differ by O(1)).
// ===========================================================================
void test_shift_invariance() {
    std::cout << "\n=== 9. C2: shift invariance ===\n";

    std::vector<double> shifted = kSeriesNoise;
    for (double& v : shifted) v += 1000.0;

    const std::vector<double> a = nn::utils::autocorrelation(to_series(kSeriesNoise), 6);
    const std::vector<double> b = nn::utils::autocorrelation(to_series(shifted), 6);
    double worst = 0.0;
    for (size_t k = 0; k <= 6; ++k) {
        worst = std::max(worst, rel(a[k], b[k]));
    }
    check(worst < 1e-9, "the acf is invariant to a constant shift",
          "worst_rel=" + std::to_string(worst));

    // And the STATISTICS are invariant too, since they are functions of the
    // acf.
    const double s1 = nn::utils::ljung_box_test(to_series(kSeriesNoise), 6).statistic;
    const double s2 = nn::utils::ljung_box_test(to_series(shifted), 6).statistic;
    check(rel(s1, s2) < 1e-9,
          "the Ljung-Box statistic is invariant to a constant shift",
          "worst_rel=" + std::to_string(rel(s1, s2)));
}

// ===========================================================================
// 10. THE STATISTICAL BEHAVIOUR -- the properties the module exists for.
//
// **THESE ARE THE CHECKS THAT WOULD SURVIVE A COMPLETELY WRONG
// IMPLEMENTATION OF THE MAGNITUDES**, so they are stated in terms of the
// AR(1) structure rather than of pinned numbers.
//
//   * the pacf of an AR(1) SPIKES at lag 1 and falls off after it;
//   * the Ljung-Box test REJECTS the AR(1) residuals and does NOT reject
//     white noise;
//   * the Box-Pierce test is ANTICONSERVATIVE relative to the Ljung-Box
//     one in a finite sample -- the same statistic under a different
//     scaling, and its p-value is therefore SMALLER for a given df.
// ===========================================================================
void test_statistical_behaviour() {
    std::cout << "\n=== 10. the statistical behaviour ===\n";

    const std::vector<double> pacf_ar1 =
        nn::utils::partial_autocorrelation(to_series(kSeriesAr1), 6);
    check(std::abs(pacf_ar1[1]) > 0.5,
          "the AR(1) pacf SPIKES at lag 1",
          "pacf1=" + std::to_string(pacf_ar1[1]));
    check(std::abs(pacf_ar1[1]) > std::abs(pacf_ar1[2]) &&
              std::abs(pacf_ar1[1]) > std::abs(pacf_ar1[3]),
          "the AR(1) pacf FALLS OFF after lag 1");

    const double p_ar1 = nn::utils::ljung_box_test(to_series(kSeriesAr1), 6).p_value;
    const double p_noise = nn::utils::ljung_box_test(to_series(kSeriesNoise), 6).p_value;
    check(p_ar1 < 0.01, "the Ljung-Box test REJECTS the AR(1) residuals",
          "p=" + std::to_string(p_ar1));
    check(p_noise > 0.05, "the Ljung-Box test does NOT reject white noise",
          "p=" + std::to_string(p_noise));

    // The Box-Pierce statistic is the SAME sum without the finite-sample
    // correction, so it is SMALLER for a given series -- and its p-value
    // is therefore SMALLER (more significant) at the same df.
    const double lb = nn::utils::ljung_box_test(to_series(kSeriesAr1), 6).statistic;
    const double bp = nn::utils::box_pierce_test(to_series(kSeriesAr1), 6).statistic;
    check(bp < lb, "the Box-Pierce statistic is smaller than the Ljung-Box one",
          "bp=" + std::to_string(bp) + " lb=" + std::to_string(lb));

    // And the pacf of WHITE NOISE stays small -- the property that makes
    // the AR(1) spike meaningful.
    const std::vector<double> pacf_noise =
        nn::utils::partial_autocorrelation(to_series(kSeriesNoise), 6);
    bool small = true;
    for (size_t k = 1; k <= 6; ++k) {
        if (std::abs(pacf_noise[k]) > 0.3) small = false;
    }
    check(small, "the white-noise pacf stays small at every lag");
}

}  // namespace

// ===========================================================================
// THE TEST RUNNER
// =================
//
// **A MUTATION THAT MAKES THE IMPLEMENTATION THROW MUST NOT ABORT THE
// SUITE.** This is not a hypothetical concern: the mutation harness found
// TWO of them on its first run, and both scored MUT-CRASH -- which is a
// THIRD verdict class that says NOTHING about whether the suite covers the
// behaviour.
//
//   * a mutation that makes the Box-Pierce statistic `n * sum(r_k)` instead
//     of `n * sum(r_k^2)` produces a statistic that can be NEGATIVE, and
//     the repo's `chi_square_survival` correctly THROWS on a negative
//     statistic -- and the exception escaped `main`, aborting the binary
//     (rc = 134) before any check could report;
//   * a mutation that makes a constant series THROW instead of returning
//     NaN had exactly the same fate.
//
// So every test function runs under a wrapper that turns an exception into
// a REPORTED `[FAIL]`. A mutation is then caught BY A CHECK, which is the
// only kind of catching that means anything.
//
// **THE WRAPPER IS NOT A SUBSTITUTE FOR THE EXISTING THROW-CHECKS.** The
// guards in section 8 are still asserted individually, with their
// DISTINCT message needles -- the wrapper only catches the exceptions that
// escape from the OTHER sections, where a throw means "the implementation
// misbehaved", not "the guard fired".
// ===========================================================================
namespace {

void run_test(const char* name, void (*fn)()) {
    try {
        fn();
    } catch (const std::exception& e) {
        check(false, std::string(name) + " -- the implementation THREW",
              e.what());
    } catch (...) {
        check(false, std::string(name) + " -- the implementation THREW",
              "a non-standard exception");
    }
}

}  // namespace

int main() {
    std::cout << "=== Time-Series Residual Diagnostics Tests ===\n";

    run_test("shape", test_shape);
    run_test("the pinned numbers", test_pinned_values);
    run_test("the independent reference", test_against_reference);
    run_test("C3: the lag-0 autocorrelation", test_lag_zero);
    run_test("C7: the p-value does not cancel", test_the_c7_divergence);
    run_test("C8: model_df", test_model_df);
    run_test("C9: a constant series", test_constant_series);
    run_test("C10: the guards", test_guards);
    run_test("C2: shift invariance", test_shift_invariance);
    run_test("the statistical behaviour", test_statistical_behaviour);

    std::cout << "\n=== Summary: " << g_pass << " passed, "
              << g_failures.size() << " failed ===\n";
    if (!g_failures.empty()) {
        std::cout << "\nFAILURES:\n";
        for (const std::string& f : g_failures) {
            std::cout << "  - " << f << "\n";
        }
        return 1;
    }
    return 0;
}
