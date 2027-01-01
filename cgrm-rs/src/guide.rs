//! What the engine accepts, in the words given to a language model.
//!
//! The proxy and the website share it, so a function described here is known in both.

pub const COMMANDS: &str = "\
- Bind value with SI unit & optional error: {\"op\":\"assert\",\"s\":\"L\",\"r\":\"v\",\"o\":145,\"err\":0.4,\"unit\":\"cm\"}\n\
- Evaluate in exact float64/SI: {\"op\":\"eval\",\"code\":\"2*pi*sqrt(L/g_0)\"}\n\
- Names are case-sensitive: M and m are two variables. Write each name exactly as you declared it.\n\
- degC and K are absolute temperatures. For a change in temperature use delta_degC or delta_K.\n\
Built-in SI constants (read-only): pi, c_0, h_planck, hbar, k_B, N_A, R_gas, e_charge, G_grav, g_0, m_e, m_p, eps_0, mu_0, sigma_sb. \
Built-in functions: molar_mass(N2), solve(expr,var,x0), integrate(expr,var,a,b), sqrt, exp, log (natural), log10, \
sin, cos, tan, asin, acos, atan, atan2(y,x), sinh, cosh, tanh, gamma, erf, abs, min, max. Angles are in radians.";

/// A declared value and a calculation, as the model should write them.
pub const EXAMPLE: &str = "\
[{\"op\":\"assert\",\"s\":\"L\",\"r\":\"v\",\"o\":145,\"err\":0.4,\"unit\":\"cm\"},{\"op\":\"eval\",\"code\":\"2*pi*sqrt(L/g_0)\"}]";

/// Lists of data. Given only when the question has some, so that other questions do not pay for it.
pub const DATA_COMMANDS: &str = "\
Lists of data share one unit; err is optional, one number or one per value: \
{\"op\":\"assert\",\"s\":\"x\",\"r\":\"v\",\"o\":[1.2,1.4,1.3],\"err\":0.1,\"unit\":\"s\"}\n\
- Summaries: mean(x), median(x), stdev(x) (sample), pstdev(x) (population), sem(x), sum(x*y), len(x).\n\
- Fits: f = fit_line(x, y) creates f_slope and f_intercept. f = fit_poly(x, y, 2) creates f_c0, f_c1, f_c2. \
f = fit_curve(y, A*exp(-k*x), A=1, k=0.1) needs starting values and creates f_A and f_k.\n\
- Tests give p: t_test(a, b), t_test(a, mean), t_test_paired(a, b), chi2_test(observed, expected), anova(a, b, c).";

pub const DATA_EXAMPLE: &str = "\
[{\"op\":\"assert\",\"s\":\"t\",\"r\":\"v\",\"o\":[1,2,3],\"unit\":\"s\"},{\"op\":\"assert\",\"s\":\"d\",\"r\":\"v\",\"o\":[2.1,3.9,6.2],\"unit\":\"m\"},{\"op\":\"eval\",\"code\":\"f = fit_line(t, d)\"}]";

/// How to use the library of laws. Given with the laws that a question is about, which `laws_for` finds.
pub const LAW_COMMANDS: &str = "\
CGRM knows these laws. If the question is about one of them, NEVER write its formula: law() gives the symbol that you want, \
already solved, and checks the units. First the name, then the symbol you want, then symbol=value for the others. \
Each one says what it is for. If the question asks for something else, write the right formula without law().";

/// Added for a question with a line. Small models work out the slope by themselves if nothing says otherwise.
const LAW_LINES: &str = " After fit_line, don't work out what the slope is: give the fit to the law, as in law(name, wanted, f).";

/// The instructions for the laws that a question may need: at most three, however many the library has.
/// `None` if the library has nothing about it, and then the model writes the formula.
pub fn laws_for(text: &str) -> Option<String> {
    let data = needs_data_tools(text);
    let found = crate::laws::for_question(text, data);
    (!found.is_empty()).then(|| format!("{LAW_COMMANDS}{}\n{found}", if data { LAW_LINES } else { "" }))
}

/// A law used with values, and one used with a line.
pub const LAW_EXAMPLE: &str = "\
[{\"op\":\"assert\",\"s\":\"m\",\"r\":\"v\",\"o\":1200,\"unit\":\"kg\"},{\"op\":\"assert\",\"s\":\"v\",\"r\":\"v\",\"o\":90,\"unit\":\"km/h\"},{\"op\":\"eval\",\"code\":\"E = law(kinetic_energy, E, m=m, v=v)\"}]";

/// Words that ask for statistics, in English and Spanish.
const DATA_KEYWORDS: &[&str] = &[
    "standard deviation", "standard error", "regression", "least squares", "best fit", "fit a line", "fit a curve",
    "t-test", "t test", "p-value", "p value", "chi-square", "chi square", "anova", "data points", "measurements",
    "desviación estándar", "desviacion estandar", "desviación típica", "desviacion tipica", "error estándar", "error estandar", "regresión", "regresion", "mínimos cuadrados",
    "minimos cuadrados", "ajuste lineal", "ajusta una", "valor p", "chi-cuadrado", "chi cuadrado", "mediciones",
];

/// Whether a question needs lists of data: it asks for statistics, or it has four numbers in a row.
pub fn needs_data_tools(text: &str) -> bool {
    let low = text.to_lowercase();
    if DATA_KEYWORDS.iter().any(|kw| low.contains(kw)) {
        return true;
    }
    let mut in_a_row = 0;
    for word in low.split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '[' | ']' | '(' | ')')) {
        if word.is_empty() {
            continue;
        }
        in_a_row = if word.trim_end_matches('.').parse::<f64>().is_ok() { in_a_row + 1 } else { 0 };
        if in_a_row == 4 {
            return true;
        }
    }
    false
}
