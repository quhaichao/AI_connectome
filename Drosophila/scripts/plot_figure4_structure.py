"""Render Fig4 o-r with the same fixed 20/20 cells and original MWU/FDR family."""
from pathlib import Path
import plot_figure4_top20_mwu as original
ROOT=Path(__file__).resolve().parents[1]

def main():
    original.OUT=ROOT/'reproduced/figure4_structure'
    original.OUT.mkdir(parents=True,exist_ok=True)
    original.main()
if __name__=='__main__':main()
