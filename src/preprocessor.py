"""
Biotech-specific text preprocessor for the Biotech NLP Pipeline.

Provides ``BiotechPreprocessor`` with methods for cleaning, normalising,
and tokenising biomedical / biotech text while preserving domain-specific
terminology (gene names, chemical formulae, organism abbreviations,
concentration units, etc.).
"""

import re
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Pre-compiled regex patterns
# ------------------------------------------------------------------

# Citation / reference patterns
_RE_BRACKET_REF = re.compile(r"\[\d+(?:[,;\s]+\d+)*\]")
_RE_PAREN_REF = re.compile(
    r"\([A-Z][a-z]+(?:\s+(?:et\s+al\.?|and\s+[A-Z][a-z]+))?,?\s*\d{4}\)"
)

# Chemical formula: sequences like C6H12O6, NaCl, H2O
_RE_CHEMICAL = re.compile(
    r"\b([A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*)*)\b"
)

# Concentration units
_RE_CONCENTRATION = re.compile(
    r"(\d+(?:\.\d+)?)\s*(mM|uM|nM|pM|fM|mg/mL|ug/mL|ng/mL|pg/mL|"
    r"mg/L|ug/L|ng/L|pg/L|mol/L|mmol/L|umol/L|nmol/L|"
    r"M|%\s*(?:w/v|v/v)|IU/mL|U/mL)\b",
    re.IGNORECASE,
)

# Gene name patterns (uppercase letters + digits, e.g. BRCA1, TP53)
_RE_GENE = re.compile(r"\b([A-Z][A-Z0-9]{1,10})\b")

# Common gene aliases (lowercase form -> standard form)
_GENE_ALIASES: Dict[str, str] = {
    "p53": "TP53",
    "p21": "CDKN1A",
    "rb": "RB1",
    "ras": "RAS",
    "myc": "MYC",
    "brca1": "BRCA1",
    "brca2": "BRCA2",
    "egfr": "EGFR",
    "her2": "ERBB2",
    "vegf": "VEGF",
    "akt": "AKT1",
    "mtor": "MTOR",
    "pten": "PTEN",
    "kras": "KRAS",
    "braf": "BRAF",
    "jak2": "JAK2",
    "abl1": "ABL1",
    "bcr": "BCR",
    "raf": "RAF1",
    "src": "SRC",
}

# Organism abbreviations -> standard forms
_ORGANISM_MAP: Dict[str, str] = {
    "e. coli": "Escherichia coli",
    "e.coli": "Escherichia coli",
    "s. cerevisiae": "Saccharomyces cerevisiae",
    "s.cerevisiae": "Saccharomyces cerevisiae",
    "s. aureus": "Staphylococcus aureus",
    "s.aureus": "Staphylococcus aureus",
    "d. melanogaster": "Drosophila melanogaster",
    "d.melanogaster": "Drosophila melanogaster",
    "c. elegans": "Caenorhabditis elegans",
    "c.elegans": "Caenorhabditis elegans",
    "m. musculus": "Mus musculus",
    "m.musculus": "Mus musculus",
    "h. sapiens": "Homo sapiens",
    "h.sapiens": "Homo sapiens",
    "a. thaliana": "Arabidopsis thaliana",
    "a.thaliana": "Arabidopsis thaliana",
    "b. subtilis": "Bacillus subtilis",
    "b.subtilis": "Bacillus subtilis",
    "p. aeruginosa": "Pseudomonas aeruginosa",
    "p.aeruginosa": "Pseudomonas aeruginosa",
    "s. pneumoniae": "Streptococcus pneumoniae",
    "s.pneumoniae": "Streptococcus pneumoniae",
    "m. tuberculosis": "Mycobacterium tuberculosis",
    "m.tuberculosis": "Mycobacterium tuberculosis",
}

# Known chemical formulae (lowercase -> normalised)
_CHEMICAL_MAP: Dict[str, str] = {
    "h2o": "H2O",
    "nacl": "NaCl",
    "co2": "CO2",
    "c6h12o6": "C6H12O6",
    "hcl": "HCl",
    "naoh": "NaOH",
    "h2so4": "H2SO4",
    "nh3": "NH3",
    "c2h5oh": "C2H5OH",
    "ch3cooh": "CH3COOH",
    "cacl2": "CaCl2",
    "kcl": "KCl",
    "mgcl2": "MgCl2",
    "h2o2": "H2O2",
    "h3po4": "H3PO4",
    "na2so4": "Na2SO4",
    "caso4": "CaSO4",
    "fe2o3": "Fe2O3",
    "atp": "ATP",
    "adp": "ADP",
    "amp": "AMP",
    "gtp": "GTP",
    "gdp": "GDP",
    "nad": "NAD",
    "nadh": "NADH",
    "nadp": "NADP",
    "nadph": "NADPH",
    "fad": "FAD",
    "fadh2": "FADH2",
    "coa": "CoA",
    "dna": "DNA",
    "rna": "RNA",
    "mrna": "mRNA",
    "trna": "tRNA",
    "rrna": "rRNA",
    "sirna": "siRNA",
    "mirna": "miRNA",
    "crispr": "CRISPR",
}

# Concentration unit canonical forms
_CONC_CANONICAL: Dict[str, str] = {
    "mm": "mM",
    "um": "uM",
    "nm": "nM",
    "pm": "pM",
    "fm": "fM",
    "mg/ml": "mg/mL",
    "ug/ml": "ug/mL",
    "ng/ml": "ng/mL",
    "pg/ml": "pg/mL",
    "mg/l": "mg/L",
    "ug/l": "ug/L",
    "ng/l": "ng/L",
    "pg/l": "pg/L",
    "mol/l": "mol/L",
    "mmol/l": "mmol/L",
    "umol/l": "umol/L",
    "nmol/l": "nmol/L",
    "iu/ml": "IU/mL",
    "u/ml": "U/mL",
}

# Whitespace / noise patterns
_RE_MULTI_SPACE = re.compile(r"\s{2,}")
_RE_URL = re.compile(r"https?://\S+")
_RE_EMAIL = re.compile(r"\S+@\S+\.\S+")
_RE_HTML_TAG = re.compile(r"<[^>]+>")

# Biotech token-boundary helpers
_RE_TOKEN_SPLIT = re.compile(
    r"(\b[A-Z][A-Z0-9]+(?:-[A-Z0-9]+)*\b"  # gene-like tokens
    r"|\b\d+(?:\.\d+)?(?:mM|uM|nM|pM|mg/mL|ug/mL|ng/mL)\b"  # conc values
    r"|\b[A-Z][a-z]?\d+(?:[A-Z][a-z]?\d*)*\b"  # formulae
    r"|[\w]+)"  # normal words
)


class BiotechPreprocessor:
    """Biotech-domain text preprocessor.

    Typical usage::

        pp = BiotechPreprocessor()
        clean = pp.preprocess_pipeline(raw_text)
    """

    def __init__(
        self,
        lowercase: bool = False,
        remove_refs: bool = True,
        normalize_genes: bool = True,
        normalize_chemicals: bool = True,
        normalize_organisms: bool = True,
        normalize_concentrations: bool = True,
    ) -> None:
        """Configure which normalisation steps are active by default.

        Args:
            lowercase: Whether to lower-case the entire text at the end.
            remove_refs: Remove citation markers.
            normalize_genes: Apply gene-name normalisation.
            normalize_chemicals: Apply chemical-formula normalisation.
            normalize_organisms: Expand organism abbreviations.
            normalize_concentrations: Canonicalise concentration units.
        """
        self.lowercase = lowercase
        self.remove_refs = remove_refs
        self.normalize_genes = normalize_genes
        self.normalize_chemicals = normalize_chemicals
        self.normalize_organisms = normalize_organisms
        self.normalize_concentrations = normalize_concentrations

    # ------------------------------------------------------------------
    # Individual cleaning steps
    # ------------------------------------------------------------------

    @staticmethod
    def clean_text(text: str) -> str:
        """General-purpose text cleaning.

        Strips HTML tags, URLs, e-mail addresses, and collapses whitespace.

        Args:
            text: Raw input string.

        Returns:
            Cleaned string.
        """
        if not text:
            return ""
        text = _RE_HTML_TAG.sub(" ", text)
        text = _RE_URL.sub(" ", text)
        text = _RE_EMAIL.sub(" ", text)
        # Remove control characters except newlines / tabs
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        text = _RE_MULTI_SPACE.sub(" ", text)
        return text.strip()

    @staticmethod
    def normalize_gene_names(text: str) -> str:
        """Normalise common gene-name aliases to their standard symbols.

        Handles lower-case aliases (``p53`` -> ``TP53``) and ensures
        known gene symbols are upper-cased consistently.

        Args:
            text: Input text.

        Returns:
            Text with normalised gene names.
        """
        if not text:
            return ""

        # Replace known lowercase aliases first
        for alias, standard in _GENE_ALIASES.items():
            pattern = re.compile(r"\b" + re.escape(alias) + r"\b", re.IGNORECASE)
            text = pattern.sub(standard, text)

        return text

    @staticmethod
    def normalize_chemical_formulas(text: str) -> str:
        """Normalise chemical formula and abbreviation casing.

        Maps common lowercase variants (``h2o`` -> ``H2O``, ``atp`` ->
        ``ATP``) to their canonical forms.

        Args:
            text: Input text.

        Returns:
            Text with normalised chemical formulae.
        """
        if not text:
            return ""

        for lower_form, canonical in _CHEMICAL_MAP.items():
            pattern = re.compile(r"\b" + re.escape(lower_form) + r"\b", re.IGNORECASE)
            text = pattern.sub(canonical, text)

        return text

    @staticmethod
    def normalize_organism_names(text: str) -> str:
        """Expand abbreviated organism names to their full binomial form.

        For example, ``E. coli`` becomes ``Escherichia coli``.

        Args:
            text: Input text.

        Returns:
            Text with expanded organism names.
        """
        if not text:
            return ""

        for abbrev, full_name in _ORGANISM_MAP.items():
            pattern = re.compile(re.escape(abbrev), re.IGNORECASE)
            text = pattern.sub(full_name, text)

        return text

    @staticmethod
    def normalize_concentration_units(text: str) -> str:
        """Canonicalise concentration-unit casing (``mm`` -> ``mM``, etc.).

        The numeric value is preserved; only the unit string is
        normalised.

        Args:
            text: Input text.

        Returns:
            Text with canonical concentration units.
        """
        if not text:
            return ""

        def _replace_unit(match: re.Match) -> str:  # type: ignore[type-arg]
            value = match.group(1)
            unit = match.group(2)
            canonical = _CONC_CANONICAL.get(unit.lower(), unit)
            return f"{value} {canonical}"

        return _RE_CONCENTRATION.sub(_replace_unit, text)

    @staticmethod
    def remove_references(text: str) -> str:
        """Remove citation markers from text.

        Handles bracketed numeric references (``[1]``, ``[1, 2]``) and
        parenthetical author-year references (``(Smith et al., 2020)``).

        Args:
            text: Input text.

        Returns:
            Text with references removed.
        """
        if not text:
            return ""
        text = _RE_BRACKET_REF.sub("", text)
        text = _RE_PAREN_REF.sub("", text)
        return _RE_MULTI_SPACE.sub(" ", text).strip()

    @staticmethod
    def tokenize_biotech(text: str) -> List[str]:
        """Tokenise text while preserving biotech-specific multi-part tokens.

        Gene names (``BRCA1``), chemical formulae (``C6H12O6``), and
        concentration expressions (``10mM``) are kept as single tokens.

        Args:
            text: Input text.

        Returns:
            A list of token strings.
        """
        if not text:
            return []
        return _RE_TOKEN_SPLIT.findall(text)

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    def preprocess_pipeline(
        self,
        text: str,
        steps: Optional[List[str]] = None,
    ) -> str:
        """Run the full preprocessing pipeline on *text*.

        When *steps* is ``None`` the pipeline uses the flags set at
        construction time.  Otherwise only the named steps are executed
        (in order).

        Recognised step names: ``clean``, ``remove_refs``, ``genes``,
        ``chemicals``, ``organisms``, ``concentrations``, ``lowercase``.

        Args:
            text: Raw input text.
            steps: Optional explicit list of step names.

        Returns:
            Preprocessed text.
        """
        if not text:
            return ""

        if steps is not None:
            dispatch = {
                "clean": self.clean_text,
                "remove_refs": self.remove_references,
                "genes": self.normalize_gene_names,
                "chemicals": self.normalize_chemical_formulas,
                "organisms": self.normalize_organism_names,
                "concentrations": self.normalize_concentration_units,
            }
            for step_name in steps:
                if step_name == "lowercase":
                    text = text.lower()
                elif step_name in dispatch:
                    text = dispatch[step_name](text)
                else:
                    logger.warning("Unknown preprocessing step: %s", step_name)
            return text

        # Default pipeline order
        text = self.clean_text(text)
        if self.remove_refs:
            text = self.remove_references(text)
        if self.normalize_genes:
            text = self.normalize_gene_names(text)
        if self.normalize_chemicals:
            text = self.normalize_chemical_formulas(text)
        if self.normalize_organisms:
            text = self.normalize_organism_names(text)
        if self.normalize_concentrations:
            text = self.normalize_concentration_units(text)
        if self.lowercase:
            text = text.lower()

        return text

    def preprocess_batch(
        self,
        texts: List[str],
        steps: Optional[List[str]] = None,
    ) -> List[str]:
        """Apply ``preprocess_pipeline`` to a list of texts.

        Args:
            texts: List of raw text strings.
            steps: Optional explicit list of step names.

        Returns:
            List of preprocessed strings.
        """
        return [self.preprocess_pipeline(t, steps=steps) for t in texts]
