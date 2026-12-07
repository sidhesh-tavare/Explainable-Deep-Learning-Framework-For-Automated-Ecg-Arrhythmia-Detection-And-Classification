"""REPORT_src.md -> FYP_Report_NITS_Format.md.
Replaces {@key} citations with IEEE numbers in order of first use (format rule) and inserts the reference list.
Reference texts are the same as in progress_report_10dec/scripts/build_report.py."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REFS = {
 "xiao": 'Q. Xiao, K. Lee, S. A. Mokhtar, I. Ismail, A. L. bin Md Pauzi, Q. Zhang, and P. Y. Lim, "Deep learning-based ECG arrhythmia classification: A systematic review," Appl. Sci., vol. 13, Art. no. 4964, 2023.',
 "kulkarni": 'N. N. Kulkarni, Nagaraja G. S., B. G. Sudarshan, and Yeriswamy M. C., "Recent advances in deep learning based arrhythmia classification using ECG and PPG signals: A systematic review," Discover Comput., vol. 29, Art. no. 666, 2026.',
 "beck": 'J. Beck and A. John, "Explainable AI (XAI) for arrhythmia detection from electrocardiograms," arXiv:2508.17294, 2025.',
 "silva": 'G. A. L. Silva, P. H. L. Silva, G. J. P. Moreira, V. L. S. Freitas, J. C. Gertrudes, and E. J. S. Luz, "A systematic review of ECG arrhythmia classification: Adherence to standards, fair evaluation, and embedded feasibility," arXiv:2503.07276, 2025.',
 "hassoon": 'B. A. Hassoon, S. Xiong, M. A. Hasson, R. Salahudeen, A. O. Abdulsalami, and T. Khan, "Dual-branch bidirectional attention fusion of temporal and hierarchical representations for robust ECG arrhythmia classification," Expert Syst. Appl., vol. 331, Art. no. 133409, 2026.',
 "ebrahimi": 'Z. Ebrahimi, M. Loni, M. Daneshtalab, and A. Gharehbaghi, "A review on deep learning methods for ECG arrhythmia classification," Expert Syst. Appl.: X, vol. 7, Art. no. 100033, 2020.',
 "ansari": 'Y. Ansari, O. Mourad, K. Qaraqe, and E. Serpedin, "Deep learning for ECG arrhythmia detection and classification: An overview of progress for period 2017-2023," Front. Physiol., vol. 14, Art. no. 1246746, 2023.',
 "alamatsaz": 'N. Alamatsaz, L. Tabatabaei, M. Yazdchi, H. Payan, N. Alamatsaz, and F. Nasimi, "A lightweight hybrid CNN-LSTM explainable model for ECG-based arrhythmia detection," Biomed. Signal Process. Control, vol. 90, Art. no. 105884, 2024.',
 "pramkeaw": 'P. Pramkeaw, W. Leangruttananon, P. Suksomboon, T. Tapianthong, and S. Kitdanarakorn, "Deep learning-based ECG arrhythmia detection system: A comparative study of CNN, RNN, and LSTM architectures," in Proc. IEEE Int. Conf. Cybernetics and Innovations (ICCI), 2026, doi: 10.1109/ICCI68752.2026.11506504.',
 "wang": 'Y. Wang and S. Rani, "Hybrid CNN-LSTM model for ECG-based arrhythmia detection in internet of medical things," Discover Internet Things, vol. 6, Art. no. 7, 2026.',
 "ibrahim": 'Sa. I. Ibrahim, "A hybrid deep learning algorithm for ECG-based heart disease classification," Sci. Rep., vol. 16, Art. no. 29911, 2026.',
 "qin": 'S. Qin, L. Han, X. Zhang, Y. Zhang, and N. Li, "ECG beat classification based on dilated multi-scale ResNet and BiLSTM," Meas. Sci. Technol., vol. 37, Art. no. 285701, 2026.',
 "reddy": 'K. K. Reddy C., A. Daduvy, V. S. Kaza, M. Shuaib, M. Mohzary, S. Alam, and A. Sheneamer, "A multi-scale convolutional LSTM-dense network for robust cardiac arrhythmia classification from ECG signals," Comput. Biol. Med., vol. 191, Art. no. 110121, 2025.',
 "elghaish": 'H. El-Ghaish and E. Eldele, "ECGTransForm: Empowering adaptive ECG arrhythmia classification framework with bidirectional transformer," Biomed. Signal Process. Control, vol. 89, Art. no. 105714, 2024.',
 "huang": 'S. Huang, S. Chen, Z. Guo, K. Ji, and M. Zhang, "MSCA-TNet based deep learning method for ECG arrhythmia classification," Sci. Rep., vol. 16, Art. no. 28152, 2026, doi: 10.1038/s41598-026-58850-y.',
 "liu": 'H. Liu, "A hybrid model combining 1D-CNN and BERT for intelligent ECG arrhythmia classification," Sci. Rep., vol. 15, Art. no. 44456, 2025.',
 "kim": 'D. Kim, K. R. Lee, D. S. Lim, K. H. Lee, J. S. Lee, D.-Y. Kim, and C.-B. Sohn, "A novel hybrid CNN-transformer model for arrhythmia detection without R-peak identification using stockwell transform," Sci. Rep., vol. 15, Art. no. 7817, 2025.',
 "chen": 'Q. Chen, C. Lian, B. Xu, Q. Zhou, Y. Su, and Z. Zeng, "Large language model-assisted multi-scale hierarchical classification of ECG signals," Knowl.-Based Syst., vol. 324, Art. no. 113807, 2025.',
 "talukder": 'M. A. Talukder, A. S. Talaat, N. J. Muna, A. Alazab, M. Kazi, and U. K. Das, "An explainable deep learning framework for trustworthy arrhythmia detection from ECG signals," Sci. Rep., vol. 15, Art. no. 39496, 2025.',
 "asha": 'V. Asha, P. Kavitha, R. Sri Gokulam, S. Ciyamala Kushbu, M. Jayashree, and N. Gayathri, "ECG arrhythmia classification a lightweight, explainable, and web-deployable deep learning framework using knowledge-distilled GAN features and Flask," Nat. Resour. Hum. Health, vol. 6, no. 14s, pp. 289-296, 2026.',
 "kavitha": 'P. Kavitha and L. Shakkeera, "An explainable deep learning framework for accurate and automated cardiac arrhythmia classification using electrocardiogram signals," Biomed. Signal Process. Control, vol. 117, Art. no. 109590, 2026.',
 "tenepalli": 'D. Tenepalli and T. M. Navamani, "Design of an explainable deep learning framework for ECG-based arrhythmia prediction," IEEE Access, vol. 13, pp. 200754-, 2025, doi: 10.1109/ACCESS.2025.3636481.',
 "jang": 'J.-H. Jang, Y.-Y. Jo, S. Kang, J. M. Son, H. S. Lee, J. Kwon, and M. S. Lee, "A novel XAI framework for explainable AI-ECG using generative counterfactual XAI (GCX)," Sci. Rep., vol. 15, Art. no. 23608, 2025.',
 "smigiel": 'S. Smigiel, K. Palczynski, and D. Ledzinski, "ECG signal classification using deep learning techniques based on the PTB-XL dataset," Entropy, vol. 23, Art. no. 1121, 2021.',
 "mehdi": 'N. A. Mehdi and A. A. Drigh, "ECG classification on PTB-XL: A data-centric approach with simplified CNN-VAE," arXiv:2603.07558, 2026.',
 "jeong": 'Y. Jeong, J. Lee, and M. Shin, "Enhancing inter-patient performance for arrhythmia classification with adversarial learning using beat-score maps," Appl. Sci., vol. 14, Art. no. 7227, 2024.',
 "ashhad": 'M. Ashhad, S. Rahmani, M. Fayiz, A. Etemad, and J. Hashemi, "Uncertainty-aware multi-view arrhythmia classification from ECG," arXiv:2506.06342, 2025.',
 "zhang": 'W. Zhang, X. Di, G. Wei, S. Geng, Z. Fu, and S. Hong, "Cardiac arrhythmia classification with rejection of ECG recordings based on uncertainty estimation from deep neural networks," Neural Comput. Appl., vol. 36, pp. 4047-4058, 2024.',
 "kachuee": 'M. Kachuee, S. Fazeli, and M. Sarrafzadeh, "ECG heartbeat classification: A deep transferable representation," in Proc. IEEE Int. Conf. Healthcare Informatics (ICHI), 2018, pp. 443-444.',
 "selvaraju": 'R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in Proc. IEEE Int. Conf. Computer Vision (ICCV), 2017, pp. 618-626.',
 "lundberg": 'S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in Proc. Advances in Neural Information Processing Systems (NeurIPS), 2017, pp. 4765-4774.',
 "ahmed": 'A. A. Ahmed, W. Ali, T. A. A. Abdullah, and S. J. Malebary, "Classifying cardiac arrhythmia from ECG signal using 1D CNN deep learning model," Mathematics, vol. 11, Art. no. 562, 2023.',
 "dechazal": 'P. de Chazal, M. O\'Dwyer, and R. B. Reilly, "Automatic classification of heartbeats using ECG morphology and heartbeat interval features," IEEE Trans. Biomed. Eng., vol. 51, no. 7, pp. 1196-1206, Jul. 2004.',
 "moody": 'G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," IEEE Eng. Med. Biol. Mag., vol. 20, no. 3, pp. 45-50, 2001.',
 "goldberger": 'A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals," Circulation, vol. 101, no. 23, pp. e215-e220, 2000.',
 "aami": 'Testing and Reporting Performance Results of Cardiac Rhythm and ST Segment Measurement Algorithms, ANSI/AAMI EC57:2012, Association for the Advancement of Medical Instrumentation, Arlington, VA, USA, 2012.',
}

src = (HERE / "REPORT_src.md").read_text(encoding="utf-8")
src = re.sub(r"<!--.*?-->\s*", "", src, count=1, flags=re.S)  # drop the source-only header comment
order = []
for k in re.findall(r"\{@(\w+)\}", src):
    if k not in REFS:
        raise SystemExit(f"unknown citation key: {k}")
    if k not in order:
        order.append(k)
num = {k: i for i, k in enumerate(order, 1)}
out = re.sub(r"\{@(\w+)\}", lambda m: f"[{num[m.group(1)]}]", src)
reflist = "\n\n".join(f"[{i}] {REFS[k]}" for i, k in enumerate(order, 1))
out = out.replace("{{REFERENCES}}", reflist)
(HERE / "FYP_Report_NITS_Format.md").write_text(out, encoding="utf-8")
print(f"{len(order)} references cited; unused keys: {sorted(set(REFS) - set(order))}")
