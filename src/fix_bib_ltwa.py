#!/usr/bin/env python3
"""Apply LTWA journal abbreviations to references_final.bib (exact replacements only)."""
BIB = r'C:\Users\Raza-SEAGUARD\Downloads\Agentic AI\reproducibility_package\references_final.bib'

MAP = {
    'journal={Annals of Statistics}': 'journal={Ann. Stat.}',
    'journal={Journal of the American Statistical Association}': 'journal={J. Am. Stat. Assoc.}',
    'journal={Advances in Neural Information Processing Systems}': 'journal={Adv. Neural Inf. Process. Syst.}',
    'journal={Harvard Journal of Law \\& Technology}': 'journal={Harv. J. Law Technol.}',
    'journal={Proceedings of the AAAI Conference on Artificial Intelligence}': 'journal={Proc. AAAI Conf. Artif. Intell.}',
    'journal={International Conference on Learning Representations}': 'journal={Int. Conf. Learn. Represent.}',
    'journal={2025 5th International Conference on Soft Computing for Security Applications (ICSCSA)}': 'journal={Proc. Int. Conf. Soft Comput. Secur. Appl. (ICSCSA)}',
    'journal={Scientific Reports}': 'journal={Sci. Rep.}',
    'journal={Journal of Machine Learning Research}': 'journal={J. Mach. Learn. Res.}',
    'journal={Foundations and Trends in Machine Learning}': 'journal={Found. Trends Mach. Learn.}',
    'journal={2023 IEEE/CVF International Conference on Computer Vision Workshops (ICCVW)}': 'journal={Proc. IEEE/CVF Int. Conf. Comput. Vis. Workshops (ICCVW)}',
    'journal={Journal of the Royal Statistical Society: Series B (Methodological)}': 'journal={J. R. Stat. Soc. Ser. B Stat. Methodol.}',
    'journal={Journal of the American Medical Informatics Association}': 'journal={J. Am. Med. Inform. Assoc.}',
    'journal={NPJ Digital Medicine}': 'journal={NPJ Digit. Med.}',
    'journal={Nature Medicine}': 'journal={Nat. Med.}',
    'journal={Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining}': 'journal={Proc. ACM SIGKDD Int. Conf. Knowl. Discov. Data Min.}',
    'journal={Annals of Mathematical Statistics}': 'journal={Ann. Math. Stat.}',
    'journal={Journal of Multivariate Analysis}': 'journal={J. Multivar. Anal.}',
    'journal={Journal of the Royal Statistical Society: Series B}': 'journal={J. R. Stat. Soc. Ser. B}',
    'journal={Proceedings of the International Conference on Machine Learning (ICML)}': 'journal={Proc. Int. Conf. Mach. Learn. (ICML)}',
    'journal={Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT*)}': 'journal={Proc. Conf. Fairness Account. Transpar. (FAT*)}',
    'journal={ACM Computing Surveys}': 'journal={ACM Comput. Surv.}',
    'journal={ACM Transactions on Interactive Intelligent Systems (TiiS)}': 'journal={ACM Trans. Interact. Intell. Syst. (TiiS)}',
}

src = open(BIB, 'r', encoding='utf-8').read()
n = 0
for old, new in MAP.items():
    cnt = src.count(old)
    if cnt:
        src = src.replace(old, new)
        n += cnt
open(BIB, 'w', encoding='utf-8', newline='\n').write(src)
print('replaced %d journal fields' % n)
