"""
========================================================================================
OCCUPIFY - MACHINE LEARNING DATA PREPROCESSING & FEATURE ENGINEERING PIPELINE
File: ml_training/data_preprocessing.py

Chức năng chính:
1. Chuyển đổi dữ liệu cào thô và thông tin ứng viên thành 23 đặc trưng chuẩn cho XGBRanker.
2. Cơ chế xử lý Missing Data an toàn (Safe Imputation & Missing Indicator Flags):
   - Đảm bảo 100% không để lọt NaN/Inf ngoài ý muốn vào khâu Inference.
   - Sử dụng các cờ chỉ báo thiếu (is_salary_negotiable, is_location_unknown) kết hợp median/default.
3. Hỗ trợ 2 chế độ với tối ưu hóa Candidate Context Caching:
   - Real-time Serving: Trích xuất ma trận đặc trưng cho Top-K ứng viên phục vụ API (< 5ms).
   - Batch Processing: Xử lý hàng loạt công việc dạng bảng.
========================================================================================
"""

import os
import re
import sys
import unicodedata
from typing import List, Dict, Any, Union
import numpy as np
import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# 23 đặc trưng chuẩn hóa theo thứ tự cố định cho XGBRanker
FEATURE_COLS = [
    # 1. Nhóm Ngữ nghĩa & Kỹ năng (8 đặc trưng)
    'semantic_similarity',
    'skill_overlap_count',
    'skill_coverage_ratio',
    'unmatched_skills_count',
    'jaccard_skill_similarity',
    'user_skill_redundancy_ratio',
    'user_skills_count',
    'job_required_skills_count',
    # 2. Nhóm Ngành nghề (1 đặc trưng)
    'is_category_match',
    # 3. Nhóm Cấp bậc (4 đặc trưng)
    'level_gap',
    'is_level_match',
    'is_underqualified',
    'is_overqualified',
    # 4. Nhóm Kinh nghiệm (3 đặc trưng)
    'experience_gap',
    'is_exp_qualified',
    'relative_exp_ratio',
    # 5. Nhóm Lương & Đãi ngộ (5 đặc trưng)
    'job_salary',
    'salary_gap',
    'is_salary_negotiable',
    'salary_ratio',
    'is_salary_affordable',
    # 6. Nhóm Địa lý (2 đặc trưng)
    'location_match',
    'is_location_unknown'
]

# Bảng ánh xạ cấp bậc ra thang số 0 -> 6
LEVEL_MAP = {
    'intern': 0.0, 'thực tập': 0.0, 'thực tập sinh': 0.0,
    'entry': 0.5, 'mới tốt nghiệp': 0.5, 'fresher': 1.0,
    'junior': 2.0, 'middle': 3.0, 'mid': 3.0, 'chuyên viên': 3.0,
    'senior': 4.0, 'lead': 4.5, 'trưởng nhóm': 4.5,
    'principal': 5.0, 'manager': 5.0, 'trưởng phòng': 5.0,
    'director': 6.0, 'giám đốc': 6.0
}

# Bảng quy đổi các cụm từ kinh nghiệm phi số
EXP_TEXT_MAP = {
    'không yêu cầu': 0.0,
    'khong yeu cau': 0.0,
    'dưới 1 năm': 0.5,
    'duoi 1 nam': 0.5,
    '>=30': 30.0
}


def remove_accents(input_str: str) -> str:
    """Loại bỏ dấu tiếng Việt chuẩn xác (xử lý cả đ/Đ và combining marks)."""
    if not input_str or not isinstance(input_str, str):
        return ""
    # Chuyển đổi đ/Đ vì NFKD không tự động tách nét gạch ngang của chữ đ
    s = input_str.replace('đ', 'd').replace('Đ', 'd')
    nfkd = unicodedata.normalize('NFKD', s)
    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower()


class JobFeaturePreprocessor:
    """Bộ tiền xử lý và trích xuất đặc trưng hai chiều (Candidate <-> Job) cho Occupify."""

    def __init__(self, default_salary_vnd: float = 25000000.0, default_exp_years: float = 2.0):
        self.default_salary_vnd = default_salary_vnd
        self.default_exp_years = default_exp_years

    @staticmethod
    def parse_skills(skills_input: Union[str, List[str], None]) -> set:
        """Phân rã chuỗi kỹ năng từ các định dạng khác nhau thành set các từ khóa chuẩn hóa."""
        if skills_input is None or (not isinstance(skills_input, list) and pd.isna(skills_input)):
            return set()
        items = skills_input if isinstance(skills_input, list) else re.split(r'[,;|\n]+', str(skills_input))
        return {s.strip().lower() for s in items if s and s.strip().lower() not in ("", "chưa cập nhật", "chua cap nhat")}

    @classmethod
    def parse_experience_years(cls, val: Any, default_exp: float = 2.0) -> float:
        """Trích xuất số năm kinh nghiệm từ số hoặc chuỗi ('1 năm', '3-5 years', 'Không yêu cầu')."""
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return default_exp
        if isinstance(val, (int, float)):
            return max(0.0, float(val))

        s = str(val).strip().lower()
        if s in EXP_TEXT_MAP:
            return EXP_TEXT_MAP[s]

        # Dạng khoảng: '3-5 years', '2 - 4 năm'
        m_range = re.search(r'(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)', s)
        if m_range:
            return (float(m_range.group(1)) + float(m_range.group(2))) / 2.0

        # Dạng số đơn: '3 năm', '2 years', '5+'
        m_single = re.search(r'(\d+(?:\.\d+)?)', s)
        if m_single:
            return float(m_single.group(1))

        return default_exp

    @staticmethod
    def parse_job_level(level_input: Any) -> float:
        """Ánh xạ chuỗi cấp bậc sang số thực từ 0.0 (Intern) đến 6.0 (Director)."""
        if not level_input or pd.isna(level_input):
            return 2.5
        s = str(level_input).strip().lower()
        for key, num in LEVEL_MAP.items():
            if key in s:
                return num
        return 2.5

    @staticmethod
    def parse_job_salary(
        salary_raw: Any = None,
        min_val: Any = None,
        max_val: Any = None,
        is_negotiable_input: Any = None,
        default_salary: float = 25000000.0
    ) -> tuple:
        """
        Chuẩn hóa lương của công việc về số thực và cờ thỏa thuận.
        Trả về: (normalized_salary: float, is_negotiable: int)
        """
        is_neg = 1 if (
            str(is_negotiable_input).strip().lower() in ("có", "true", "1", "yes")
            or (salary_raw and any(w in str(salary_raw).lower() for w in ["thương lượng", "negotiate", "thoa thuan", "cạnh tranh"]))
        ) else 0

        sal_min = float(min_val) if pd.notna(min_val) and min_val is not None else None
        sal_max = float(max_val) if pd.notna(max_val) and max_val is not None else None

        if sal_min and sal_max and sal_min > 0 and sal_max > 0:
            return (sal_min + sal_max) / 2.0, is_neg
        if sal_max and sal_max > 0:
            return sal_max, is_neg
        if sal_min and sal_min > 0:
            return sal_min, is_neg

        return default_salary, 1

    @staticmethod
    def compute_location_match(user_loc: Any, job_loc: Any) -> tuple:
        """
        So khớp địa điểm làm việc giữa ứng viên và công việc.
        Trả về: (location_match: float, is_location_unknown: int)
        """
        if job_loc is None or (not isinstance(job_loc, list) and pd.isna(job_loc)) or str(job_loc).strip() in ("Chưa rõ", "Unknown", ""):
            return 0.5, 1

        j_str = remove_accents(str(job_loc))
        if user_loc is None or (not isinstance(user_loc, list) and pd.isna(user_loc)) or str(user_loc).strip() in ("Chưa rõ", ""):
            return 0.5, 0

        user_locs = user_loc if isinstance(user_loc, list) else str(user_loc).split(',')
        for u_raw in user_locs:
            u = remove_accents(str(u_raw).strip())
            if not u:
                continue
            if u in j_str or j_str in u:
                return 1.0, 0
            # Nhận diện các thành phố lớn có nhiều biến thể gọi tên
            if any(c in u for c in ("hcm", "ho chi minh", "sai gon")) and any(c in j_str for c in ("hcm", "ho chi minh", "sai gon")):
                return 1.0, 0
            if "ha noi" in u and "ha noi" in j_str:
                return 1.0, 0
            if "da nang" in u and "da nang" in j_str:
                return 1.0, 0

        return 0.0, 0

    def prepare_candidate_context(self, candidate: Dict[str, Any]) -> Dict[str, Any]:
        """Trích xuất và chuẩn hóa thông tin ứng viên 1 lần duy nhất (giảm tải CPU khi duyệt nhiều jobs)."""
        u_skills = self.parse_skills(candidate.get('skills', []))
        sal = candidate.get('expected_salary') or candidate.get('actual_salary') or self.default_salary_vnd
        try:
            sal = float(sal) if float(sal) > 0 else self.default_salary_vnd
        except (ValueError, TypeError):
            sal = self.default_salary_vnd

        return {
            'skills': u_skills,
            'skills_count': len(u_skills),
            'role': str(candidate.get('role') or candidate.get('role_category') or candidate.get('Nganh_Nghe') or '').strip().lower(),
            'level': self.parse_job_level(candidate.get('level') or candidate.get('target_level')),
            'exp': self.parse_experience_years(candidate.get('experience_years') or candidate.get('years_experience'), self.default_exp_years),
            'salary': sal,
            'location': candidate.get('location') or candidate.get('locations'),
            'semantic_similarity': candidate.get('semantic_similarity')
        }

    def extract_feature_dict(self, candidate: Dict[str, Any], job: Dict[str, Any]) -> Dict[str, float]:
        """
        Trích xuất chính xác 23 đặc trưng chuẩn hóa từ 1 cặp (Candidate, Job).
        Hỗ trợ cả candidate dict gốc hoặc prepared context từ prepare_candidate_context.
        """
        # Kiểm tra xem candidate đã được tiền xử lý context chưa
        if 'skills_count' in candidate and isinstance(candidate.get('skills'), set):
            c_ctx = candidate
        else:
            c_ctx = self.prepare_candidate_context(candidate)

        user_skills = c_ctx['skills']
        u_cnt = c_ctx['skills_count']
        job_skills = self.parse_skills(job.get('skills') or job.get('Ky_Nang') or job.get('required_skills'))
        j_cnt = len(job_skills)
        overlap = len(user_skills & job_skills)

        skill_coverage = round(overlap / max(j_cnt, 1), 4)
        unmatched_cnt = max(j_cnt - overlap, 0)
        jaccard = round(overlap / max(u_cnt + j_cnt - overlap, 1), 4)
        redundancy = round(max(u_cnt - overlap, 0) / max(u_cnt, 1), 4)

        # Ngữ nghĩa
        sem_sim = c_ctx['semantic_similarity'] or job.get('semantic_similarity') or job.get('similarity') or 0.5
        sem_sim = float(np.clip(sem_sim, 0.0, 1.0))

        # Ngành nghề
        u_role = c_ctx['role']
        j_role = str(job.get('role_category') or job.get('Nganh_Nghe') or '').strip().lower()
        is_cat_match = 1 if (u_role and j_role and (u_role in j_role or j_role in u_role)) else 0

        # Cấp bậc
        u_lvl = c_ctx['level']
        j_lvl = self.parse_job_level(job.get('job_level') or job.get('Cap_Bac'))
        lvl_gap = round(u_lvl - j_lvl, 2)
        is_lvl_match = 1 if abs(lvl_gap) <= 0.25 else 0
        is_under = 1 if lvl_gap <= -0.5 else 0
        is_over = 1 if lvl_gap >= 1.5 else 0

        # Kinh nghiệm
        u_exp = c_ctx['exp']
        j_exp = self.parse_experience_years(job.get('experience') or job.get('Kinh_Nghiem'), self.default_exp_years)
        exp_gap = round(u_exp - j_exp, 2)
        is_exp_qual = 1 if exp_gap >= 0.0 else 0
        rel_exp_ratio = round(float(np.clip(u_exp / max(j_exp, 1.0), 0.0, 3.0)), 4)

        # Lương & Đãi ngộ
        u_sal = c_ctx['salary']
        j_sal, is_neg = self.parse_job_salary(
            salary_raw=job.get('salary_raw') or job.get('Luong_Hien_Thi'),
            min_val=job.get('salary_min') or job.get('Luong_Toi_Thieu'),
            max_val=job.get('salary_max') or job.get('Luong_Toi_Da'),
            is_negotiable_input=job.get('salary_is_negotiable') or job.get('Luong_Thoa_Thuan'),
            default_salary=self.default_salary_vnd
        )

        sal_gap = round(float(np.clip(u_sal - j_sal, -80000000.0, 80000000.0)), 2)
        sal_ratio = round(float(np.clip(u_sal / max(j_sal, 1000.0), 0.2, 5.0)), 4)
        is_sal_afford = 1 if j_sal >= u_sal else 0

        # Địa lý
        loc_match, is_loc_unknown = self.compute_location_match(c_ctx['location'], job.get('locations') or job.get('Dia_Diem'))

        return {
            'semantic_similarity': sem_sim,
            'skill_overlap_count': overlap,
            'skill_coverage_ratio': skill_coverage,
            'unmatched_skills_count': unmatched_cnt,
            'jaccard_skill_similarity': jaccard,
            'user_skill_redundancy_ratio': redundancy,
            'user_skills_count': u_cnt,
            'job_required_skills_count': j_cnt,
            'is_category_match': is_cat_match,
            'level_gap': lvl_gap,
            'is_level_match': is_lvl_match,
            'is_underqualified': is_under,
            'is_overqualified': is_over,
            'experience_gap': exp_gap,
            'is_exp_qualified': is_exp_qual,
            'relative_exp_ratio': rel_exp_ratio,
            'job_salary': j_sal,
            'salary_gap': sal_gap,
            'is_salary_negotiable': is_neg,
            'salary_ratio': sal_ratio,
            'is_salary_affordable': is_sal_afford,
            'location_match': loc_match,
            'is_location_unknown': is_loc_unknown
        }

    def transform(self, candidate: Dict[str, Any], jobs_list: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Biến đổi danh sách việc làm và hồ sơ ứng viên thành DataFrame 23 đặc trưng chuẩn.
        Sử dụng Candidate Context Caching để tăng tốc độ.
        """
        c_ctx = self.prepare_candidate_context(candidate)
        rows = [self.extract_feature_dict(c_ctx, job) for job in jobs_list]
        return pd.DataFrame(rows, columns=FEATURE_COLS)

    def transform_tabular_jobs(self, tabular_csv_path: str, candidate_profile: Dict[str, Any]) -> pd.DataFrame:
        """Nạp file CSV dạng bảng và trích xuất đặc trưng cho một ứng viên cụ thể."""
        print(f"  -> Đang đọc file CSV dạng bảng: {tabular_csv_path}...")
        df_raw = pd.read_csv(tabular_csv_path)
        jobs_list = df_raw.to_dict('records')
        print(f"  -> Bắt đầu trích xuất 23 đặc trưng cho {len(jobs_list):,} công việc...")
        return self.transform(candidate_profile, jobs_list)


def validate_feature_matrix(df: pd.DataFrame) -> bool:
    """Kiểm tra tính hợp lệ của ma trận đặc trưng trước khi đưa vào XGBoost."""
    if list(df.columns) != FEATURE_COLS:
        missing = [c for c in FEATURE_COLS if c not in df.columns]
        extra = [c for c in df.columns if c not in FEATURE_COLS]
        raise ValueError(f"Sai lệch cột đặc trưng! Thiếu: {missing}, Thừa: {extra}")

    nan_count = int(df.isna().sum().sum())
    if nan_count > 0:
        raise ValueError(f"Phát hiện {nan_count} giá trị NaN trong ma trận đặc trưng!")

    inf_count = int(np.isinf(df.to_numpy(dtype=float)).sum())
    if inf_count > 0:
        raise ValueError(f"Phát hiện {inf_count} giá trị Inf trong ma trận đặc trưng!")

    return True


if __name__ == '__main__':
    print("==================================================================")
    print("KIỂM THỬ MODULE TIỀN XỬ LÝ & TRÍCH XUẤT ĐẶC TRƯNG (DATA PREPROCESSING)")
    print("==================================================================")

    preprocessor = JobFeaturePreprocessor()

    # 1. Thử nghiệm trên dữ liệu giả lập từ Serving API
    sample_candidate = {
        "user_id": "u123",
        "role": "software",
        "level": "Middle",
        "location": "Đà Nẵng",
        "skills": ["Python", "FastAPI", "PostgreSQL", "Docker"],
        "expected_salary": 30000000.0,
        "experience_years": 3.0
    }

    sample_jobs = [
        {
            "id": "job_01",
            "title": "Senior Python Backend Developer",
            "Nganh_Nghe": "software",
            "Cap_Bac": "Senior",
            "Kinh_Nghiem": "3-5 years",
            "Luong_Hien_Thi": "35-45 triệu",
            "Luong_Toi_Thieu": 35000000.0,
            "Luong_Toi_Da": 45000000.0,
            "Luong_Thoa_Thuan": "Không",
            "Ky_Nang": "Python, FastAPI, Docker, Kubernetes, AWS",
            "Dia_Diem": "Đà Nẵng, Việt Nam",
            "semantic_similarity": 0.88
        },
        {
            "id": "job_02",
            "title": "Nhân viên Kinh doanh Dự án",
            "Nganh_Nghe": "sales_marketing",
            "Cap_Bac": "Middle",
            "Kinh_Nghiem": "Không yêu cầu",
            "Luong_Hien_Thi": "Thương lượng",
            "Luong_Toi_Thieu": np.nan,
            "Luong_Toi_Da": np.nan,
            "Luong_Thoa_Thuan": "Có",
            "Ky_Nang": "Chưa cập nhật",
            "Dia_Diem": "Chưa rõ",
            "semantic_similarity": 0.32
        }
    ]

    df_sample = preprocessor.transform(sample_candidate, sample_jobs)
    print("\n✓ Ma trận đặc trưng trích xuất từ 2 job mẫu (23 đặc trưng):")
    print(df_sample.T)

    # 2. Kiểm thử hợp lệ
    validate_feature_matrix(df_sample)
    print("\n✓ Kiểm tra tính toàn vẹn (validate_feature_matrix): HOÀN TOÀN HỢP LỆ (0 NaN, 0 Inf)!")
    print(f"✓ Location match check cho 'Đà Nẵng': {df_sample['location_match'].tolist()} (Job 1 match = 1.0)")
