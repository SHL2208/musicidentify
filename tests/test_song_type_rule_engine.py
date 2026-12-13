"""Unit tests cho Tầng 1: SongTypeRuleEngine."""

from __future__ import annotations

from backend.core.models.song_type import DecisionSource, SongType
from backend.services.song_type_rule_engine import SongTypeRuleEngine


class _FakeCatalogRepo:
    def get_famous_cover_catalog(self) -> dict[str, str]:
        return {"cắt đôi nỗi sầu": "Tăng Duy Tân", "hoa nở không màu": "Hoài Lâm"}

    def get_famous_remix_catalog(self) -> set[str]:
        return {"vinahouse nonstop"}

    def get_specialized_cover_channels(self) -> set[str]:
        return {"hương ly official"}


def test_rule_engine_explicit_cover_and_remix():
    engine = SongTypeRuleEngine(catalog_repo=_FakeCatalogRepo())

    res_cover = engine.classify("Hoa Nở Không Màu (Cover)", "Ca Sĩ B")
    assert res_cover.song_type == SongType.COVER
    assert res_cover.source == DecisionSource.RULE_KEYWORD
    assert res_cover.confidence >= 0.9

    res_remix = engine.classify("Đừng Làm Trái Tim Anh Đau (Vinahouse Remix)", "DJ X")
    assert res_remix.song_type == SongType.REMIX
    assert res_remix.source == DecisionSource.RULE_KEYWORD


def test_rule_engine_lofi_cover_conflict_prefers_remix():
    engine = SongTypeRuleEngine(catalog_repo=_FakeCatalogRepo())
    res = engine.classify("Cắt Đôi Nỗi Sầu (Lofi Cover)", "Ca Sĩ C")
    assert res.song_type == SongType.REMIX
    assert res.source == DecisionSource.RULE_KEYWORD


def test_rule_engine_live_separated_from_original():
    engine = SongTypeRuleEngine(catalog_repo=_FakeCatalogRepo())
    res = engine.classify("Nàng Thơ (Live Session)", "Hoàng Dũng")
    assert res.song_type == SongType.LIVE
    assert res.confidence >= 0.9


def test_rule_engine_catalog_cover_and_original():
    engine = SongTypeRuleEngine(catalog_repo=_FakeCatalogRepo())

    res_cov = engine.classify("Cắt Đôi Nỗi Sầu", "Nguyễn Văn A")
    assert res_cov.song_type == SongType.COVER
    assert res_cov.source == DecisionSource.CATALOG
    assert res_cov.original_artist == "Tăng Duy Tân"

    res_orig = engine.classify("Cắt Đôi Nỗi Sầu", "Tăng Duy Tân")
    assert res_orig.song_type == SongType.ORIGINAL
    assert res_orig.source == DecisionSource.CATALOG


def test_rule_engine_specialized_cover_channel_and_ai_voice():
    engine = SongTypeRuleEngine(catalog_repo=_FakeCatalogRepo())

    res_ch = engine.classify("Bài Hát Bất Kỳ", "Hương Ly Official")
    assert res_ch.song_type == SongType.COVER
    assert res_ch.source == DecisionSource.CATALOG

    res_ai = engine.classify("Bài Hát Mới", "AI Voice Clone Studio")
    assert res_ai.song_type == SongType.COVER
    assert res_ai.source == DecisionSource.RULE_KEYWORD


def test_rule_engine_plain_title_returns_uncertain():
    engine = SongTypeRuleEngine(catalog_repo=_FakeCatalogRepo())
    res = engine.classify("Một Bài Hát Chưa Rõ Nguồn", "Nghệ Sĩ Lạ")
    assert res.song_type == SongType.UNCERTAIN
    assert res.confidence == 0.0


def test_rule_engine_mashup_fullmix_and_wdm_artist_guard():
    engine = SongTypeRuleEngine(catalog_repo=None)
    res_mashup = engine.classify("Về Đây Em Lo (Mashup 3 in 1)", "DC Tâm, Huỳnh Ái Vy")
    assert res_mashup.song_type == SongType.REMIX

    res_fullmix = engine.classify("The Extraordinary Ordinary_Fullmix", "TienYinMen")
    assert res_fullmix.song_type == SongType.REMIX

    # Không bắt nhầm tên nghệ sĩ 'WDM' thành từ khóa REMIX
    res_wdm = engine.classify("CÓ ĐÁNG KHÔNG NÀO", "Hana Cẩm Tiên, WDM")
    assert res_wdm.song_type == SongType.UNCERTAIN

    # Liên khúc không có Remix/Live -> trả UNCERTAIN kèm gợi ý Liên khúc để Gemini phân biệt
    res_lk = engine.classify("Lk Hỡi Người Tình + Trời còn mưa mãi", "Giang Hồng Ngọc")
    assert res_lk.song_type == SongType.UNCERTAIN
    assert any("Liên khúc" in r for r in res_lk.reasons)

    # Liên khúc có Remix -> vẫn chốt REMIX ngay ở Tầng 1
    res_lk_remix = engine.classify("Lk Nhạc Trẻ (Vinahouse Remix)", "DJ")
    assert res_lk_remix.song_type == SongType.REMIX


def test_rule_engine_p0_live_precedence_artist_guard_and_genre_remix():
    engine = SongTypeRuleEngine(catalog_repo=None)

    # LIVE ưu tiên trước 'version' (REMIX_PATTERN) và 'live acoustic' (COVER_KEYWORD_PATTERN)
    res_live_ver = engine.classify("VESO0 (Live Version)", "Ngọc Dolil, Xám, M.A.D Live")
    assert res_live_ver.song_type == SongType.LIVE

    res_live_ac = engine.classify("Lệ Thuộc (Live Acoustic)", "AhuiiMusic")
    assert res_live_ac.song_type == SongType.LIVE

    # Nghệ danh 'Ca Sĩ Giấu Mặt' không bị bắt nhầm thành COVER ở Tầng 1
    res_csgm = engine.classify("Ly Biệt", "Đào Nguyễn Ánh, Ca Sĩ Giấu Mặt")
    assert res_csgm.song_type == SongType.UNCERTAIN

    # Nghệ sĩ có chữ 'Cover' rõ ràng vẫn bắt COVER
    res_enny = engine.classify("Cả Đời Này Nợ Em", "Enny Cover, WDM, HT Vocal")
    assert res_enny.song_type == SongType.COVER

    # Bản phối đổi thể loại trong ngoặc -> REMIX
    for title in (
        "Nhắn Nhủ (RnB Soul)",
        "Chuyện Không Mong Muốn (Rumba)",
        "Rước Em Làm Dâu (Cha Cha Cha)",
        "Thương Từng Phút Giây (Pop Ballad)",
        'IDNAT (MIXSET "SAY HI" #1)',
        "NOEL ANH CƯỚI AI (Deluxe)",
        "Cứ Đi Rồi Sẽ Đến (Binie Slap House)",
        "Cứ Đi Rồi Sẽ Đến (Cinematic)",
    ):
        assert engine.classify(title, "Ca Sĩ A").song_type == SongType.REMIX, title
