import re
s=open('jetscape_correlations.tex').read()
s=re.sub(r"\\input\{\.\./ana/(tab_[a-z_]+)\.tex\}", lambda m: open(f"../ana/{m.group(1)}.tex").read().strip(), s)
s=s.replace(r"\begin{document}", "\\emergencystretch=3em\n\\begin{document}",1)
open('jetscape_correlations_full.tex','w').write(s)
