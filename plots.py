"""Визуализация истории обучения в Jupyter без дополнительных пакетов."""
import json
from pathlib import Path


def chart():
    # Обе кривые используют одинаковые границы оси внутри каждого графика.
    histories = [json.loads(Path(f).read_text(encoding='utf8'))['history']
                 for f in ('cnn_metrics.json', 'mixed_metrics.json')]
    colors = ['#1555a4', '#b6421e']
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="345" viewBox="0 0 840 345">',
           '<rect width="840" height="345" fill="white"/>',
           '<g font-family="Arial,sans-serif" font-size="13" fill="#16293e">']
    for i, title in enumerate(('Исходная CNN', 'CNN с разными длинами')):
        x = 170 + i*245
        svg.append(f'<path d="M{x} 24 h30" stroke="{colors[i]}" stroke-width="3"/>')
        svg.append(f'<text x="{x+40}" y="29">{title}</text>')
    for x, key, title, low, high in [(65, 'loss', 'Средняя потеря на обучении', 0, 1.3),
                                     (485, 'validation', 'Точность языка на валидации', .85, 1)]:
        svg.append(f'<text x="{x}" y="65" font-weight="bold">{title}</text>')
        for tick in range(6):
            y = 282 - 39*tick
            value = low + tick*(high-low)/5
            label = f'{value:.0%}' if key == 'validation' else f'{value:.2f}'
            svg.append(f'<path d="M{x} {y} h320" stroke="#d4ddea"/>')
            svg.append(f'<text x="{x-9}" y="{y+4}" text-anchor="end">{label}</text>')
        for color, history in zip(colors, histories):
            coords = []
            for item in history:
                px = x + (item['epoch']-1)*320/(len(history)-1)
                py = 282 - 195*(item[key]-low)/(high-low)
                coords.append(f'{px:.1f},{py:.1f}')
            points = ' '.join(coords)
            svg.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.6" fill="none"/>')
        for epoch in (1, 4, 8, 12, 16):
            px = x + (epoch-1)*320/15
            svg.append(f'<text x="{px}" y="305" text-anchor="middle">{epoch}</text>')
        svg.append(f'<text x="{x+142}" y="331">Эпоха</text>')
    return ''.join(svg) + '</g></svg>'
