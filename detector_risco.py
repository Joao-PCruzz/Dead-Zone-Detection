import os
from collections import defaultdict, deque
import cv2
import numpy as np
from ultralytics import YOLO
from shapely.geometry import Point, LineString

# 1. Carrega o modelo treinado
model = YOLO("models/best.pt")

# Caminhos de entrada e saída
VIDEO_ENTRADA = "SynthSite/videos/veo3.1_0044.mp4"
VIDEO_SAIDA = "videos/resultado_zona_queda_3d.mp4"
os.makedirs(os.path.dirname(VIDEO_SAIDA), exist_ok=True)

# Limiares de confiança específicos por classe
CONF_CARGA = 0.22
CONF_PERSON = 0.45

# Parâmetros físicos e de movimento (em unidades métricas reais)
ALTURA_MEDIA_TRABALHADOR_M = 1.75
ALTURA_SEGURA_MANUSEIO_M = 0.50   # <= 0.5m do solo: carga segura para manuseio/guia
RAIO_BASE_CARGA_M = 1.20          # Raio mínimo de segurança no solo (metros)
LIMIAR_MOVIMENTO_M = 0.08         # Deslocamento mínimo (metros) em 4 frames

cap = cv2.VideoCapture(VIDEO_ENTRADA)
if not cap.isOpened():
    raise FileNotFoundError(f"Não foi possível abrir o vídeo: {VIDEO_ENTRADA}")

largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(VIDEO_SAIDA, fourcc, fps, (largura, altura))

nomes_classes = model.names
historico_cargas_3d = defaultdict(lambda: deque(maxlen=10))


class CalibradorEspacial3D:
    """
    Mapeia coordenadas de imagem (u, v) no plano do solo (Z = 0) para coordenadas
    métricas reais (X, Y) em metros e projeta volumes 3D de volta para a câmera.
    """
    def __init__(self, img_w, img_h, pts_imagem=None, largura_real_m=12.0, profundidade_real_m=16.0):
        if pts_imagem is None:
            pts_imagem = np.float32([
                [img_w * 0.28, img_h * 0.42],  # Fundo esquerdo do pátio
                [img_w * 0.72, img_h * 0.42],  # Fundo direito do pátio
                [img_w * 0.95, img_h * 0.95],  # Frente direita do pátio
                [img_w * 0.05, img_h * 0.95],  # Frente esquerda do pátio
            ])

        pts_mundo_m = np.float32([
            [0.0, profundidade_real_m],
            [largura_real_m, profundidade_real_m],
            [largura_real_m, 0.0],
            [0.0, 0.0],
        ])

        self.H_img_para_mundo = cv2.getPerspectiveTransform(pts_imagem, pts_mundo_m)
        self.H_mundo_para_img = cv2.getPerspectiveTransform(pts_mundo_m, pts_imagem)

    def pixel_para_metros(self, u, v):
        pt = np.array([[[u, v]]], dtype=np.float32)
        mundo = cv2.perspectiveTransform(pt, self.H_img_para_mundo)[0][0]
        return float(mundo[0]), float(mundo[1])

    def metros_para_pixel(self, X, Y):
        pt = np.array([[[X, Y]]], dtype=np.float32)
        img = cv2.perspectiveTransform(pt, self.H_mundo_para_img)[0][0]
        return int(round(img[0])), int(round(img[1]))

    def escala_pixels_por_metro_no_ponto(self, X, Y):
        u0, _ = self.metros_para_pixel(X, Y)
        u1, _ = self.metros_para_pixel(X + 1.0, Y)
        return max(abs(u1 - u0), 1.0)

    def gerar_circulo_risco_projetado(self, Xc, Yc, raio_m, num_pontos=36):
        angulos = np.linspace(0, 2 * np.pi, num_pontos, endpoint=False)
        pts_mundo = np.array([
            [[Xc + raio_m * np.cos(a), Yc + raio_m * np.sin(a)]]
            for a in angulos
        ], dtype=np.float32)

        pts_img = cv2.perspectiveTransform(pts_mundo, self.H_mundo_para_img)
        pontos_pixel = [(int(round(p[0][0])), int(round(p[0][1]))) for p in pts_img]
        return pontos_pixel, Point(Xc, Yc).buffer(raio_m)


calibrador = CalibradorEspacial3D(largura, altura)


def verificar_movimento_3d(track_id, X, Y, Z):
    if track_id == -1:
        return False, 0.0, 0.0, 0.0

    hist = historico_cargas_3d[track_id]
    hist.append((X, Y, Z))

    if len(hist) < 4:
        return False, 0.0, 0.0, 0.0

    ant_X, ant_Y, ant_Z = hist[-4]
    dX = X - ant_X
    dY = Y - ant_Y
    dZ = Z - ant_Z
    deslocamento_m = np.sqrt(dX**2 + dY**2 + dZ**2)

    return deslocamento_m > LIMIAR_MOVIMENTO_M, dX, dY, dZ


# Cria janela redimensionável para exibir o processamento ao vivo
JANELA = "PRUMO 3D - Monitoramento Zona de Queda (Pressione 'q' para sair)"
cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, conf=min(CONF_CARGA, CONF_PERSON), verbose=False)

    cargas_detectadas = []
    trabalhadores = []

    if results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy().astype(int)
        confs = results[0].boxes.conf.cpu().numpy()
        ids = (
            results[0].boxes.id.cpu().numpy().astype(int)
            if results[0].boxes.id is not None
            else [-1] * len(boxes)
        )

        for box, cls_id, track_id, conf in zip(boxes, classes, ids, confs):
            x1, y1, x2, y2 = map(int, box)
            nome = nomes_classes[cls_id]

            if nome == "carga" and conf >= CONF_CARGA:
                cargas_detectadas.append({
                    "id": track_id,
                    "box": (x1, y1, x2, y2),
                    "conf": conf,
                    "cx": (x1 + x2) / 2.0,
                    "cy": (y1 + y2) / 2.0,
                })

            elif nome == "person" and conf >= CONF_PERSON:
                alt_pessoa_px = max(y2 - y1, 1)
                larg_pessoa_px = x2 - x1

                y_contato = int(y2 - 0.08 * alt_pessoa_px)
                margem_x = int(0.20 * larg_pessoa_px)
                pt_esq = (x1 + margem_x, y_contato)
                pt_dir = (x2 - margem_x, y_contato)

                X_esq, Y_esq = calibrador.pixel_para_metros(*pt_esq)
                X_dir, Y_dir = calibrador.pixel_para_metros(*pt_dir)
                X_centro, Y_centro = calibrador.pixel_para_metros((x1 + x2) / 2.0, y_contato)

                px_por_metro_local = alt_pessoa_px / ALTURA_MEDIA_TRABALHADOR_M

                trabalhadores.append({
                    "id": track_id,
                    "box": (x1, y1, x2, y2),
                    "cx": (x1 + x2) / 2.0,
                    "y_solo": y_contato,
                    "X": X_centro,
                    "Y": Y_centro,
                    "px_por_metro": px_por_metro_local,
                    "linha_pes_m": LineString([(X_esq, Y_esq), (X_dir, Y_dir)]),
                    "pt_esq": pt_esq,
                    "pt_dir": pt_dir,
                })

    zonas_risco = []
    zonas_manuseio = []

    for carga in cargas_detectadas:
        x1, y1, x2, y2 = carga["box"]
        track_id = carga["id"]
        cx = carga["cx"]
        cy = carga["cy"]
        largura_carga_px = x2 - x1

        if trabalhadores:
            proximos = [
                t for t in trabalhadores
                if abs(t["cx"] - cx) <= max(largura * 0.30, largura_carga_px * 1.5)
            ]
            ref_grupo = proximos if proximos else trabalhadores
            y_solo_ref = float(np.median([t["y_solo"] for t in ref_grupo]))
            px_por_m_ref = float(np.median([t["px_por_metro"] for t in ref_grupo]))
        else:
            y_solo_ref = min(altura - 10, int(y2 + altura * 0.12))
            Xc_tmp, Yc_tmp = calibrador.pixel_para_metros(cx, y_solo_ref)
            px_por_m_ref = calibrador.escala_pixels_por_metro_no_ponto(Xc_tmp, Yc_tmp)

        v_solo = int(np.clip(y_solo_ref, y2, altura - 5))

        Xc, Yc = calibrador.pixel_para_metros(cx, v_solo)
        dist_solo_px = max(0.0, v_solo - y2)
        Zc = dist_solo_px / max(px_por_m_ref, 1.0)

        largura_carga_m = largura_carga_px / max(px_por_m_ref, 1.0)
        em_movimento, dX, dY, dZ = verificar_movimento_3d(track_id, Xc, Yc, Zc)

        segura_manuseio = Zc <= ALTURA_SEGURA_MANUSEIO_M
        if segura_manuseio:
            nivel_alt = "MANUSEIO"
            fator_pendulo = 1.0
            cor_normal = (255, 200, 0)
        elif Zc < 1.5:
            nivel_alt = "BAIXA"
            fator_pendulo = 1.05
            cor_normal = (255, 0, 180)
        elif Zc < 4.0:
            nivel_alt = "MEDIA"
            fator_pendulo = 1.20
            cor_normal = (255, 0, 180)
        else:
            nivel_alt = "ALTA"
            fator_pendulo = 1.35
            cor_normal = (255, 0, 180)

        raio_risco_m = max(RAIO_BASE_CARGA_M, (largura_carga_m * 0.65) * fator_pendulo)
        Xc_pred = Xc + (dX * 2.5 if em_movimento else 0.0)
        Yc_pred = Yc + (dY * 2.5 if em_movimento else 0.0)

        pontos_zona_px, poligono_zona_m = calibrador.gerar_circulo_risco_projetado(
            Xc_pred, Yc_pred, raio_risco_m
        )

        if em_movimento:
            cor_caixa_carga = (0, 0, 255)
            status_mov = "MOVENDO"
        else:
            cor_caixa_carga = cor_normal
            status_mov = "PARADA"

        cv2.rectangle(frame, (x1, y1), (x2, y2), cor_caixa_carga, 2)
        if em_movimento:
            pt_ini = (int(cx), int(cy))
            pt_fim = calibrador.metros_para_pixel(Xc + dX * 4.0, Yc + dY * 4.0)
            cv2.arrowedLine(frame, pt_ini, pt_fim, (0, 0, 255), 2, cv2.LINE_AA, tipLength=0.35)

        label_carga = (
            f"CARGA #{track_id} | 3D:({Xc:.1f},{Yc:.1f},Z={Zc:.1f}m) [{nivel_alt}] [{status_mov}]"
        )
        cv2.putText(frame, label_carga, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, cor_caixa_carga, 2)

        centro_solo_px = calibrador.metros_para_pixel(Xc_pred, Yc_pred)
        if segura_manuseio:
            zonas_manuseio.append((poligono_zona_m, pontos_zona_px, (int(cx), int(y2)), centro_solo_px))
        else:
            zonas_risco.append((poligono_zona_m, pontos_zona_px, (int(cx), int(y2)), centro_solo_px))

    overlay = frame.copy()
    alerta_ativo = False

    for _, pts_px, _, _ in zonas_manuseio:
        pts_np = np.array(pts_px, dtype=np.int32)
        cv2.fillPoly(overlay, [pts_np], (255, 200, 0))
        cv2.polylines(frame, [pts_np], True, (255, 180, 0), 2)

    for _, pts_px, topo_linha, base_linha in zonas_risco:
        pts_np = np.array(pts_px, dtype=np.int32)
        cv2.fillPoly(overlay, [pts_np], (0, 165, 255))
        cv2.polylines(frame, [pts_np], True, (0, 140, 255), 2)
        cv2.line(frame, topo_linha, base_linha, (0, 255, 255), 2, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.30, frame, 0.70, 0, frame)

    for trab in trabalhadores:
        x1, y1, x2, y2 = trab["box"]
        em_perigo = any(poly_m.intersects(trab["linha_pes_m"]) for poly_m, _, _, _ in zonas_risco)

        if em_perigo:
            alerta_ativo = True
            cor = (0, 0, 255)
            status = f"PERIGO! ID #{trab['id']} ({trab['X']:.1f}m, {trab['Y']:.1f}m)"
        else:
            cor = (0, 220, 0)
            status = f"OK #{trab['id']}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), cor, 2)
        cv2.line(frame, trab["pt_esq"], trab["pt_dir"], cor, 3)
        cv2.putText(frame, status, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, cor, 2)

    if alerta_ativo:
        cv2.rectangle(frame, (0, 0), (largura, 45), (0, 0, 200), -1)
        cv2.putText(frame, "ALERTA 3D: TRABALHADOR NA ZONA DE QUEDA DE CARGA!", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2)

    # Grava no arquivo de saída e exibe na tela ao vivo
    out.write(frame)
    cv2.imshow(JANELA, frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Processamento 3D concluído! Vídeo salvo em: {VIDEO_SAIDA}")