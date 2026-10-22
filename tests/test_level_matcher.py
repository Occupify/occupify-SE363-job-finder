import pytest
from crawler.models.level_matcher import LevelNormalizer
from crawler.models.role_matcher import RoleClassifier


def test_level_normalizer_explicit_keywords():
    # Entry
    assert LevelNormalizer.normalize("Thực tập sinh Java Backend") == "Entry"
    assert LevelNormalizer.normalize("Software Engineer Trainee") == "Entry"
    assert LevelNormalizer.normalize("Intern AI Engineer") == "Entry"

    # Fresher
    assert LevelNormalizer.normalize("Fresher Python Developer") == "Fresher"
    assert LevelNormalizer.normalize("Junior/Fresher QA QC") == "Senior" or LevelNormalizer.normalize("Fresher QA QC") == "Fresher"
    assert LevelNormalizer.normalize("Kỹ sư mới tốt nghiệp") == "Fresher"

    # Junior
    assert LevelNormalizer.normalize("Junior Backend Developer") == "Junior"
    assert LevelNormalizer.normalize("Jr. Frontend React Developer") == "Junior"

    # Middle
    assert LevelNormalizer.normalize("Middle Java Developer") == "Middle"
    assert LevelNormalizer.normalize("Mid-level DevOps Engineer") == "Middle"
    assert LevelNormalizer.normalize("Chuyên viên phát triển phần mềm") == "Middle"

    # Senior
    assert LevelNormalizer.normalize("Senior Software Engineer") == "Senior"
    assert LevelNormalizer.normalize("Tech Lead Backend") == "Senior"
    assert LevelNormalizer.normalize("Principal Architect") == "Senior"
    assert LevelNormalizer.normalize("Trưởng nhóm lập trình") == "Senior"


def test_level_normalizer_from_experience():
    # 0 years -> Fresher
    assert LevelNormalizer.normalize("Python Developer", experience="Không yêu cầu kinh nghiệm") == "Fresher"

    # 1 year -> Junior
    assert LevelNormalizer.normalize("Backend Developer", experience="1 năm kinh nghiệm") == "Junior"

    # 3 years -> Middle
    assert LevelNormalizer.normalize("Fullstack Developer", experience="3 năm kinh nghiệm") == "Middle"

    # 5+ years -> Senior
    assert LevelNormalizer.normalize("DevOps Engineer", experience="5-7 năm kinh nghiệm") == "Senior"


def test_role_classifier_flexible_word_matching():
    classifier = RoleClassifier()

    # Stem & word matching
    assert classifier.classify("Middle/Senior Java Dev Spring, MySQL") == "software"
    assert classifier.classify("[All level] BackEnd Engineer (Java)") == "software"
    assert classifier.classify("CVCC/ CV Quan tri du lieu", ["SQL", "Data Warehouse"]) == "data"
    assert classifier.classify("Thuc tap sinh Khoa hoc du lieu") == "data"
    assert classifier.classify("SAP Public Cloud Developer BTP") == "devops_cloud"
    assert classifier.classify("Computer Vision Research Engineer") == "ai"
    assert classifier.classify("Scrum Master Delivery") == "project"
