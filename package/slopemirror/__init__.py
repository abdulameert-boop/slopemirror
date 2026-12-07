"""SlopeMirror: random-slope selection with false discovery rate control."""
from .core import (SlopeMirrorResult, select_random_slopes, designs_from_dataframe, cross_fitted_statistics, multifold_statistics,
                   benjamini_hochberg, benjamini_yekutieli, knockoff_plus)
from .lrt import lrt_full, lrt_select
__version__ = "0.3.1"
