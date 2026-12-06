"""مولّد تلقائياً — مكتبة fast_bss_eval لـ APL.

مكتبة fast_bss_eval للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية fast_bss_eval، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

FAST_BSS_EVAL_FUNCS = {
    "فاست_بس_يفال_بس_يفال_ساورسيس": "fast_bss_eval.bss_eval_sources",
    "فاست_بس_يفال_تورتش_سكال_ينفاريانت_بيرويس_سي_سدر_لوس": "fast_bss_eval.torch.scale_invariant.pairwise_si_sdr_loss",
    "فاست_بس_يفال_تورتش_سكال_ينفاريانت_سي_بس_يفال_ساورسيس": "fast_bss_eval.torch.scale_invariant.si_bss_eval_sources",
    "فاست_بس_يفال_تورتش_سكال_ينفاريانت_سي_سدر": "fast_bss_eval.torch.scale_invariant.si_sdr",
    "فاست_بس_يفال_تورتش_سكال_ينفاريانت_سي_سدر_بيت_لوس": "fast_bss_eval.torch.scale_invariant.si_sdr_pit_loss",
    "فاست_بس_يفال_تورتش_سكال_ينفاريانت_سي_سدر_لوس": "fast_bss_eval.torch.scale_invariant.si_sdr_loss",
    "فاست_بس_يفال_تورتش_كجد_بلوك_تويبليتز_كونجوجات_جرادينت": "fast_bss_eval.torch.cgd.block_toeplitz_conjugate_gradient",
    "فاست_بس_يفال_تورتش_كجد_بلوك_تويبليتز_وبيراتور": "fast_bss_eval.torch.cgd.BlockToeplitzOperator",
    "فاست_بس_يفال_تورتش_كجد_بلوك_سيركولانت_بريكونديتيونير_وبيراتور": "fast_bss_eval.torch.cgd.BlockCirculantPreconditionerOperator",
    "فاست_بس_يفال_تورتش_كجد_تويبليتز_كونجوجات_جرادينت": "fast_bss_eval.torch.cgd.toeplitz_conjugate_gradient",
    "فاست_بس_يفال_تورتش_كجد_سيركولانت_بريكونديتيونير_وبيراتور": "fast_bss_eval.torch.cgd.CirculantPreconditionerOperator",
    "فاست_بس_يفال_تورتش_كجد_كونجوجات_جرادينت": "fast_bss_eval.torch.cgd.conjugate_gradient",
    "فاست_بس_يفال_تورتش_كجد_متماثل_تويبليتز_وبيراتور": "fast_bss_eval.torch.cgd.SymmetricToeplitzOperator",
    "فاست_بس_يفال_تورتش_كجد_وبتيمال_متماثل_سيركولانت_بريكوند_كولومن": "fast_bss_eval.torch.cgd.optimal_symmetric_circulant_precond_column",
    "فاست_بس_يفال_تورتش_كجد_وبتيمال_نونسيميتريك_سيركولانت_بريكوند_كولومن": "fast_bss_eval.torch.cgd.optimal_nonsymmetric_circulant_precond_column",
    "فاست_بس_يفال_تورتش_كجد_يدينتيتي_وبيراتور": "fast_bss_eval.torch.cgd.IdentityOperator",
    "فاست_بس_يفال_تورتش_كجد_ينير_برود": "fast_bss_eval.torch.cgd.inner_prod",
    "فاست_بس_يفال_تورتش_كومباتيبيليتي_رفت": "fast_bss_eval.torch.compatibility.rfft",
    "فاست_بس_يفال_تورتش_كومباتيبيليتي_سولف": "fast_bss_eval.torch.compatibility.solve",
    "فاست_بس_يفال_تورتش_كومباتيبيليتي_يرفت": "fast_bss_eval.torch.compatibility.irfft",
    "فاست_بس_يفال_تورتش_كومباتيبيليتي_ينسوم": "fast_bss_eval.torch.compatibility.einsum",
    "فاست_بس_يفال_تورتش_كومباتيبيليتي_ينسوم_كومبليكس": "fast_bss_eval.torch.compatibility.einsum_complex",
    "فاست_بس_يفال_تورتش_كومباتيبيليتي_ينف": "fast_bss_eval.torch.compatibility.inv",
    "فاست_بس_يفال_تورتش_لينالج_بلوك_تويبليتز": "fast_bss_eval.torch.linalg.block_toeplitz",
    "فاست_بس_يفال_تورتش_لينالج_تويبليتز": "fast_bss_eval.torch.linalg.toeplitz",
    "فاست_بس_يفال_تورتش_لينالج_هانكيل_عرض": "fast_bss_eval.torch.linalg.hankel_view",
    "فاست_بس_يفال_تورتش_ميتريكس_بس_يفال_ساورسيس": "fast_bss_eval.torch.metrics.bss_eval_sources",
    "فاست_بس_يفال_تورتش_ميتريكس_بيرويس_سدر_لوس": "fast_bss_eval.torch.metrics.pairwise_sdr_loss",
    "فاست_بس_يفال_تورتش_ميتريكس_سدر": "fast_bss_eval.torch.metrics.sdr",
    "فاست_بس_يفال_تورتش_ميتريكس_سدر_بيت_لوس": "fast_bss_eval.torch.metrics.sdr_pit_loss",
    "فاست_بس_يفال_تورتش_ميتريكس_سدر_لوس": "fast_bss_eval.torch.metrics.sdr_loss",
    "فاست_بس_يفال_تورتش_ميتريكس_سكوار_كوسين_ميتريكس": "fast_bss_eval.torch.metrics.square_cosine_metrics",
    "فاست_بس_يفال_تورتش_ميتريكس_سكوار_كوسين_ميتريكس_طول_واحد_صفّي": "fast_bss_eval.torch.metrics.square_cosine_metrics_length_one_filter",
    "فاست_بس_يفال_تورتش_ميتريكس_كومبوت_إحصاءات": "fast_bss_eval.torch.metrics.compute_stats",
    "فاست_بس_يفال_تورتش_ميتريكس_كومبوت_إحصاءات_2": "fast_bss_eval.torch.metrics.compute_stats_2",
    "فاست_بس_يفال_تورتش_هونجاريان_لينير_مجموع_اسيجنمينت": "fast_bss_eval.torch.hungarian.linear_sum_assignment",
    "فاست_بس_يفال_سدر": "fast_bss_eval.sdr",
    "فاست_بس_يفال_سدر_بيت_لوس": "fast_bss_eval.sdr_pit_loss",
    "فاست_بس_يفال_سدر_لوس": "fast_bss_eval.sdr_loss",
    "فاست_بس_يفال_سي_بس_يفال_ساورسيس": "fast_bss_eval.si_bss_eval_sources",
    "فاست_بس_يفال_سي_سدر": "fast_bss_eval.si_sdr",
    "فاست_بس_يفال_سي_سدر_بيت_لوس": "fast_bss_eval.si_sdr_pit_loss",
    "فاست_بس_يفال_سي_سدر_لوس": "fast_bss_eval.si_sdr_loss",
    "فاست_بس_يفال_نومبي_سكال_ينفاريانت_بيرويس_سي_سدر_لوس": "fast_bss_eval.numpy.scale_invariant.pairwise_si_sdr_loss",
    "فاست_بس_يفال_نومبي_سكال_ينفاريانت_سي_بس_يفال_ساورسيس": "fast_bss_eval.numpy.scale_invariant.si_bss_eval_sources",
    "فاست_بس_يفال_نومبي_سكال_ينفاريانت_سي_سدر": "fast_bss_eval.numpy.scale_invariant.si_sdr",
    "فاست_بس_يفال_نومبي_سكال_ينفاريانت_سي_سدر_بيت_لوس": "fast_bss_eval.numpy.scale_invariant.si_sdr_pit_loss",
    "فاست_بس_يفال_نومبي_سكال_ينفاريانت_سي_سدر_لوس": "fast_bss_eval.numpy.scale_invariant.si_sdr_loss",
    "فاست_بس_يفال_نومبي_كجد_بلوك_تويبليتز_كونجوجات_جرادينت": "fast_bss_eval.numpy.cgd.block_toeplitz_conjugate_gradient",
    "فاست_بس_يفال_نومبي_كجد_بلوك_تويبليتز_وبيراتور": "fast_bss_eval.numpy.cgd.BlockToeplitzOperator",
    "فاست_بس_يفال_نومبي_كجد_بلوك_سيركولانت_بريكونديتيونير_وبيراتور": "fast_bss_eval.numpy.cgd.BlockCirculantPreconditionerOperator",
    "فاست_بس_يفال_نومبي_كجد_تويبليتز_كونجوجات_جرادينت": "fast_bss_eval.numpy.cgd.toeplitz_conjugate_gradient",
    "فاست_بس_يفال_نومبي_كجد_سيركولانت_بريكونديتيونير_وبيراتور": "fast_bss_eval.numpy.cgd.CirculantPreconditionerOperator",
    "فاست_بس_يفال_نومبي_كجد_كونجوجات_جرادينت": "fast_bss_eval.numpy.cgd.conjugate_gradient",
    "فاست_بس_يفال_نومبي_كجد_متماثل_تويبليتز_وبيراتور": "fast_bss_eval.numpy.cgd.SymmetricToeplitzOperator",
    "فاست_بس_يفال_نومبي_كجد_وبتيمال_متماثل_سيركولانت_بريكوند_كولومن": "fast_bss_eval.numpy.cgd.optimal_symmetric_circulant_precond_column",
    "فاست_بس_يفال_نومبي_كجد_وبتيمال_نونسيميتريك_سيركولانت_بريكوند_كولومن": "fast_bss_eval.numpy.cgd.optimal_nonsymmetric_circulant_precond_column",
    "فاست_بس_يفال_نومبي_كجد_يدينتيتي_وبيراتور": "fast_bss_eval.numpy.cgd.IdentityOperator",
    "فاست_بس_يفال_نومبي_كجد_ينير_برود": "fast_bss_eval.numpy.cgd.inner_prod",
    "فاست_بس_يفال_نومبي_لينالج_بلوك_تويبليتز": "fast_bss_eval.numpy.linalg.block_toeplitz",
    "فاست_بس_يفال_نومبي_لينالج_تويبليتز": "fast_bss_eval.numpy.linalg.toeplitz",
    "فاست_بس_يفال_نومبي_لينالج_هانكيل_عرض": "fast_bss_eval.numpy.linalg.hankel_view",
    "فاست_بس_يفال_نومبي_ميتريكس_بس_يفال_ساورسيس": "fast_bss_eval.numpy.metrics.bss_eval_sources",
    "فاست_بس_يفال_نومبي_ميتريكس_بيرويس_سدر_لوس": "fast_bss_eval.numpy.metrics.pairwise_sdr_loss",
    "فاست_بس_يفال_نومبي_ميتريكس_سدر": "fast_bss_eval.numpy.metrics.sdr",
    "فاست_بس_يفال_نومبي_ميتريكس_سدر_بيت_لوس": "fast_bss_eval.numpy.metrics.sdr_pit_loss",
    "فاست_بس_يفال_نومبي_ميتريكس_سدر_لوس": "fast_bss_eval.numpy.metrics.sdr_loss",
    "فاست_بس_يفال_نومبي_ميتريكس_سكوار_كوسين_ميتريكس": "fast_bss_eval.numpy.metrics.square_cosine_metrics",
    "فاست_بس_يفال_نومبي_ميتريكس_سكوار_كوسين_ميتريكس_طول_واحد_صفّي": "fast_bss_eval.numpy.metrics.square_cosine_metrics_length_one_filter",
    "فاست_بس_يفال_نومبي_ميتريكس_كومبوت_إحصاءات": "fast_bss_eval.numpy.metrics.compute_stats",
    "فاست_بس_يفال_نومبي_ميتريكس_كومبوت_إحصاءات_2": "fast_bss_eval.numpy.metrics.compute_stats_2",
    "فاست_بس_يفال_نومبي_هيلبيرس_قيّد": "fast_bss_eval.numpy.helpers.clamp",
}

FAST_BSS_EVAL_CONSTS = {
}

IMPORT_MODULES = ['fast_bss_eval', 'fast_bss_eval.numpy.cgd', 'fast_bss_eval.numpy.helpers', 'fast_bss_eval.numpy.linalg', 'fast_bss_eval.numpy.metrics', 'fast_bss_eval.numpy.scale_invariant', 'fast_bss_eval.torch.cgd', 'fast_bss_eval.torch.compatibility', 'fast_bss_eval.torch.hungarian', 'fast_bss_eval.torch.linalg', 'fast_bss_eval.torch.metrics', 'fast_bss_eval.torch.scale_invariant']
IMPORT_CHECK = r"(?<![\w.])(?:fast_bss_eval)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

FAST_BSS_EVAL_HELP = [
    "# fast_bss_eval - مكتبة fast_bss_eval للغة APL",
]

_FAST_BSS_EVAL_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _fast_bss_eval_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in FAST_BSS_EVAL_CONSTS:
        return FAST_BSS_EVAL_CONSTS[word]
    if word in FAST_BSS_EVAL_FUNCS:
        return FAST_BSS_EVAL_FUNCS[word] + (open_paren or "")
    return match.group(0)


def FAST_BSS_EVAL_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _FAST_BSS_EVAL_TOKEN.sub(_fast_bss_eval_replace, text)
