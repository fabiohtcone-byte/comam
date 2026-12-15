"""Motores de OCR otimizados para baixa latência em CPU e alta precisão em manuscritos.

Arquiteturas disponíveis:
- trocr-fast (padrão): EasyOCR CRNN direto (sem CRAFT) + TrOCR-Small FP32 em lote (~5–8 s/folha).
- trocr-cascade: trocr-fast com escalonamento cirúrgico para TrOCR-Base apenas nas células que falharem (~8–12 s/folha).
- easyocr: CRNN direto sem detector CRAFT nas células (~2–3 s/folha).
- trocr: TrOCR-Base completo em todas as células manuscritas.
- tesseract: Tesseract OCR local (quando instalado no sistema).
"""
from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

from .config import DIGITS_ALLOWLIST, Settings, find_local_tessdata, find_tesseract

log = logging.getLogger(__name__)


class OCREngine(ABC):
    name = "base"

    @abstractmethod
    def read_cell(self, img: np.ndarray, digits_only: bool = False) -> tuple[str, float]:
        """Lê uma célula já recortada (tons de cinza, tinta escura sobre fundo branco)."""

    def read_cells_batch(self, imgs: list[np.ndarray], digits_only: bool = False) -> list[tuple[str, float]]:
        return [self.read_cell(im, digits_only=digits_only) for im in imgs]

    def read_page(self, img: np.ndarray) -> str:
        raise NotImplementedError


# --------------------------------------------------------------------------- #
class TesseractEngine(OCREngine):
    name = "tesseract"

    def __init__(self, settings: Settings):
        import pytesseract

        self._pt = pytesseract
        cmd = settings.tesseract_cmd or find_tesseract()
        if not cmd:
            raise RuntimeError(
                "Tesseract não encontrado. Instale-o (https://github.com/UB-Mannheim/tesseract/wiki) "
                "ou informe o caminho do executável."
            )
        pytesseract.pytesseract.tesseract_cmd = cmd
        tessdata = settings.tessdata_dir or find_local_tessdata()
        self._base_cfg = f'--tessdata-dir "{tessdata.replace(chr(92), "/")}"' if tessdata else ""
        try:
            langs = set(pytesseract.get_languages(config=self._base_cfg))
        except Exception:  # noqa: BLE001
            langs = set()
        self.lang = "por" if "por" in langs else "eng"
        if self.lang != "por":
            log.warning("Idioma 'por' do Tesseract indisponível; usando 'eng'.")

    def _data(self, img: np.ndarray, psm: int, whitelist: str | None) -> tuple[list[str], list[float]]:
        cfg = f"{self._base_cfg} --oem 1 --psm {psm}"
        if whitelist:
            cfg += f" -c tessedit_char_whitelist={whitelist}"
        data = self._pt.image_to_data(img, lang=self.lang, config=cfg, output_type=self._pt.Output.DICT)
        words, confs = [], []
        for txt, conf in zip(data["text"], data["conf"]):
            txt = str(txt).strip()
            try:
                conf = float(conf)
            except (TypeError, ValueError):
                conf = -1
            if txt and conf >= 0:
                words.append(txt)
                confs.append(conf / 100.0)
        return words, confs

    def read_cell(self, img: np.ndarray, digits_only: bool = False) -> tuple[str, float]:
        words, confs = self._data(img, psm=7, whitelist=DIGITS_ALLOWLIST if digits_only else None)
        if not words:
            return "", 0.0
        return " ".join(words), float(min(confs))

    def read_page(self, img: np.ndarray) -> str:
        return self._pt.image_to_string(img, lang=self.lang, config=f"{self._base_cfg} --oem 1 --psm 4")


# --------------------------------------------------------------------------- #
class EasyOCREngine(OCREngine):
    name = "easyocr"

    def __init__(self, settings: Settings):
        import easyocr

        local_dir = Path(__file__).resolve().parent.parent / ".runtime" / "easyocr_models" / "model"
        kwargs: dict = {"gpu": settings.use_gpu, "verbose": False}
        if local_dir.is_dir():
            kwargs["model_storage_directory"] = str(local_dir)
            kwargs["download_enabled"] = False
        self.reader = easyocr.Reader(["pt", "en"], **kwargs)

    def read_cell(self, img: np.ndarray, digits_only: bool = False) -> tuple[str, float]:
        """Reconhecimento CRNN direto (sem detector CRAFT VGG-16): ~15 ms por célula vs ~900 ms."""
        allow = DIGITS_ALLOWLIST if digits_only else None
        # Se a faixa for muito larga (ex.: 2 células combinadas ou 2 horários distantes), usa readtext leve
        h, w = img.shape[:2]
        if w > h * 4.2:
            res = self.reader.readtext(img, allowlist=allow, detail=1, paragraph=False, canvas_size=640)
            res = [r for r in res if str(r[1]).strip()]
            if res:
                res.sort(key=lambda r: min(p[0] for p in r[0]))
                return " ".join(str(r[1]).strip() for r in res), float(min(r[2] for r in res))

        res = self.reader.recognize(img, allowlist=allow, detail=1, paragraph=False)
        res = [r for r in res if str(r[1]).strip()]
        if not res:
            return "", 0.0
        res.sort(key=lambda r: min(p[0] for p in r[0]))
        text = " ".join(str(r[1]).strip() for r in res)
        return text, float(min(r[2] for r in res))

    def read_page(self, img: np.ndarray) -> str:
        """Lê cabeçalho/rodapé reduzindo largura para ~920 px (~6x mais rápido no CRAFT)."""
        h, w = img.shape[:2]
        work = img
        if w > 920:
            s = 920.0 / w
            work = cv2.resize(img, (920, max(16, int(round(h * s)))), interpolation=cv2.INTER_AREA)
        res = self.reader.readtext(work, detail=1, paragraph=False, canvas_size=920, mag_ratio=1.0)
        items = []
        for box, txt, _conf in res:
            ys = [p[1] for p in box]
            xs = [p[0] for p in box]
            items.append(((min(ys) + max(ys)) / 2, min(xs), max(ys) - min(ys), txt))
        items.sort()
        lines, current, last_y = [], [], None
        for y, x, bh, txt in items:
            if last_y is not None and abs(y - last_y) > max(bh, 10) * 0.6:
                lines.append(" ".join(t for _, t in sorted(current)))
                current = []
            current.append((x, txt))
            last_y = y
        if current:
            lines.append(" ".join(t for _, t in sorted(current)))
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
class TrOCREngine(OCREngine):
    MODELS = {
        "trocr": "microsoft/trocr-base-handwritten",
        "trocr-small": "microsoft/trocr-small-handwritten",
    }

    def __init__(self, settings: Settings, variant: str = "trocr-small"):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self.name = variant
        model_id = self.MODELS.get(variant, self.MODELS["trocr-small"])
        self.torch = torch
        if not settings.use_gpu:
            threads = max(2, min((os.cpu_count() or 4) - 1, 8))
            torch.set_num_threads(threads)
        self.device = "cuda" if settings.use_gpu and torch.cuda.is_available() else "cpu"

        cache_dir = Path(__file__).resolve().parent.parent / ".runtime" / "hf_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        local_only = any(cache_dir.glob(f"models--{model_id.replace('/', '--')}*"))
        try:
            self.processor = TrOCRProcessor.from_pretrained(
                model_id, cache_dir=str(cache_dir), local_files_only=local_only
            )
            self.model = (
                VisionEncoderDecoderModel.from_pretrained(
                    model_id, cache_dir=str(cache_dir), local_files_only=local_only
                )
                .to(self.device)
                .eval()
            )
        except Exception:
            self.processor = TrOCRProcessor.from_pretrained(model_id, cache_dir=str(cache_dir))
            self.model = (
                VisionEncoderDecoderModel.from_pretrained(model_id, cache_dir=str(cache_dir))
                .to(self.device)
                .eval()
            )
        self._digits_mask = self._build_digits_vocab_mask()
        self._default_batch = 24 if variant == "trocr-small" else 16

    def _build_digits_vocab_mask(self):
        """Máscara de vocabulário estrita (0-9 : / - .) compatível com RoBERTa (Ġ) e SentencePiece (▁)."""
        tok = self.processor.tokenizer
        dec_cfg = getattr(self.model.config, "decoder", self.model.config)
        vocab_size = int(getattr(dec_cfg, "vocab_size", len(tok)))
        allowed_ids: set[int] = set()

        for sp_id in (
            tok.eos_token_id,
            tok.bos_token_id,
            tok.pad_token_id,
            getattr(dec_cfg, "decoder_start_token_id", None),
        ):
            if sp_id is not None and 0 <= sp_id < vocab_size:
                allowed_ids.add(int(sp_id))

        allowed_raw_chars = set("0123456789:/-.Ġ▁ ")
        for piece, tid in tok.get_vocab().items():
            if piece and 0 <= tid < vocab_size and all(ch in allowed_raw_chars for ch in piece):
                allowed_ids.add(int(tid))

        # Garante todos os tokens BPE/SentencePiece reais usados em horários 00..59
        samples = [str(d) for d in range(10)] + [":", "/", "-", "."]
        samples += [f"{n:02d}" for n in range(60)] + [f" {n:02d}" for n in range(60)] + [f"{h:02d}:" for h in range(24)]
        for s_tok in samples:
            for tid in tok.encode(s_tok, add_special_tokens=False):
                if 0 <= tid < vocab_size:
                    allowed_ids.add(int(tid))

        mask = self.torch.full((vocab_size,), float("-inf"), device=self.device)
        idx_tensor = self.torch.tensor(sorted(allowed_ids), dtype=self.torch.long, device=self.device)
        mask[idx_tensor] = 0.0
        return mask

    def read_cells_batch(
        self, imgs: list[np.ndarray], digits_only: bool = False, batch_size: int | None = None
    ) -> list[tuple[str, float]]:
        if not imgs:
            return []
        from PIL import Image
        from transformers import LogitsProcessor, LogitsProcessorList

        bs = batch_size or self._default_batch
        logits_proc = None
        if digits_only:
            vocab_mask = self._digits_mask

            class _DigitsConstraint(LogitsProcessor):
                def __call__(self, input_ids, scores):
                    return scores + vocab_mask[: scores.shape[-1]]

            logits_proc = LogitsProcessorList([_DigitsConstraint()])

        dec_cfg = getattr(self.model.config, "decoder", self.model.config)
        pad_id = dec_cfg.pad_token_id if dec_cfg.pad_token_id is not None else -1
        eos_id = dec_cfg.eos_token_id if dec_cfg.eos_token_id is not None else -1
        results: list[tuple[str, float]] = []

        for start in range(0, len(imgs), bs):
            chunk = imgs[start : start + bs]
            pil_imgs = [
                Image.fromarray(
                    cv2.cvtColor(im, cv2.COLOR_GRAY2RGB) if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                )
                for im in chunk
            ]
            pixel_values = self.processor(images=pil_imgs, return_tensors="pt").pixel_values.to(self.device)
            gen_kwargs = {
                "max_new_tokens": 7,
                "num_beams": 1,
                "use_cache": True,
                "output_scores": True,
                "return_dict_in_generate": True,
            }
            if logits_proc is not None:
                gen_kwargs["logits_processor"] = logits_proc
                gen_kwargs["min_new_tokens"] = 2

            with self.torch.inference_mode():
                out = self.model.generate(pixel_values, **gen_kwargs)

            texts = self.processor.batch_decode(out.sequences, skip_special_tokens=True)
            gen_tokens = out.sequences[:, 1:]
            n_steps = len(out.scores)
            gen_tokens = gen_tokens[:, :n_steps]

            if n_steps > 0:
                step_probs = [
                    self.torch.softmax(step_logits, dim=-1)
                    .gather(1, gen_tokens[:, t : t + 1])
                    .squeeze(1)
                    for t, step_logits in enumerate(out.scores)
                ]
                probs_mat = self.torch.stack(step_probs, dim=1)
            else:
                probs_mat = self.torch.zeros((len(texts), 1), device=self.device)

            for i, txt in enumerate(texts):
                row_probs = probs_mat[i]
                row_toks = gen_tokens[i]
                valid_mask = (row_toks != pad_id) & (row_toks != eos_id)
                valid_probs = row_probs[valid_mask] if valid_mask.any() else row_probs[:1]
                conf = float(valid_probs.mean().item()) if valid_probs.numel() else 0.0
                results.append((txt.strip(), min(max(conf, 0.0), 1.0)))
        return results

    def read_cell(self, img: np.ndarray, digits_only: bool = False) -> tuple[str, float]:
        return self.read_cells_batch([img], digits_only=digits_only)[0]


# --------------------------------------------------------------------------- #
def _try(name: str, settings: Settings) -> OCREngine | None:
    try:
        if name in ("trocr-fast", "trocr-small"):
            return TrOCREngine(settings, variant="trocr-small")
        if name in ("trocr", "trocr-base"):
            return TrOCREngine(settings, variant="trocr")
        if name == "easyocr":
            return EasyOCREngine(settings)
        if name == "tesseract":
            return TesseractEngine(settings)
        return None
    except Exception as exc:  # noqa: BLE001
        log.warning("Motor OCR '%s' indisponível: %s", name, exc)
        return None


class EngineSet:
    """Conjunto coordenado de motores para extração rápida em cascata:
    - `fast_crnn` (EasyOCR sem CRAFT): resolve instantaneamente células impressas e dígitos muito nítidos.
    - `cell` (TrOCR-Small por padrão): resolve manuscritos em lote rápido (~5 s/página).
    - `heavy_cell` (TrOCR-Base opcional no modo `trocr-cascade`): acionado apenas em ~5–10 células difíceis.
    """

    def __init__(self, settings: Settings):
        self.mode = settings.engine
        self.heavy_cell: OCREngine | None = None

        if settings.engine == "trocr-cascade":
            self.cell = _try("trocr-small", settings)
            self.heavy_cell = _try("trocr", settings)
            if self.cell is None:
                self.cell, self.heavy_cell = self.heavy_cell, None
        else:
            self.cell = _try(settings.engine, settings)

        if self.cell is None:
            for alt in ("trocr-small", "easyocr", "trocr", "tesseract"):
                if alt != settings.engine and (eng := _try(alt, settings)):
                    log.warning("Usando '%s' como motor das células.", alt)
                    self.cell = eng
                    break
        if self.cell is None:
            raise RuntimeError("Nenhum motor de OCR disponível.")

        # Motor dedicado de alta precisão acionado APENAS nas ~2–6 células preenchidas de Hora extra (< 0.7s/pág)
        self.overtime_heavy: OCREngine | None = self.heavy_cell
        if self.overtime_heavy is None and settings.engine == "trocr-fast":
            self.overtime_heavy = _try("trocr", settings)

        # Motor rápido de página/texto impresso (Tesseract se instalado, + EasyOCR CRNN rápido)
        self.easy: EasyOCREngine | None = (
            self.cell if isinstance(self.cell, EasyOCREngine) else _try("easyocr", settings)  # type: ignore[assignment]
        )
        tess = self.cell if isinstance(self.cell, TesseractEngine) else _try("tesseract", settings)
        self.page: OCREngine = tess or self.easy or self.cell
        self.printed: OCREngine = self.easy or self.page
        self.secondary: OCREngine | None = None
        if settings.ensemble:
            if self.easy is not None and self.easy is not self.cell:
                self.secondary = self.easy
            elif tess is not None and tess is not self.cell:
                self.secondary = tess

    def describe(self) -> str:
        hv = f" -> {self.heavy_cell.name}" if self.heavy_cell else ""
        sec = self.secondary.name if self.secondary else "—"
        return f"manuscrito: {self.cell.name}{hv} | impresso/CRNN: {self.printed.name} | apoio: {sec}"
