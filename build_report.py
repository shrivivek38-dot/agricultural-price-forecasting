"""Build the PDF portfolio report from the audited results and checked-in charts."""

from io import BytesIO
from pathlib import Path

import fitz
import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Flowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from analysis import analyze
from config import MODEL_NAMES, ROOT

NAVY = colors.HexColor('#182d3b')
TEAL = colors.HexColor('#087b70')
SLATE = colors.HexColor('#4b606c')
PALE = colors.HexColor('#eaf4f1')
GRID = colors.HexColor('#dee9e8')
FONT = 'ProjectSans'
BOLD = 'ProjectSans-Bold'
MARGIN = 47
WIDTH = A4[0] - 2 * MARGIN


class ChartSlot(Flowable):
    def __init__(self, path, positions):
        super().__init__()
        self.path = path
        self.positions = positions
        with fitz.open(path) as svg:
            bounds = svg[0].rect
        self.width = WIDTH
        self.height = WIDTH * bounds.height / bounds.width

    def draw(self):
        x, y = self.canv.absolutePosition(0, 0)
        self.positions.append((self.canv.getPageNumber() - 1, x, y, self.height, self.path))


def font_styles():
    fonts = Path(matplotlib.get_data_path()) / 'fonts' / 'ttf'
    pdfmetrics.registerFont(TTFont(FONT, str(fonts / 'DejaVuSans.ttf')))
    pdfmetrics.registerFont(TTFont(BOLD, str(fonts / 'DejaVuSans-Bold.ttf')))
    pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=BOLD)
    return {key: ParagraphStyle(key, fontName=font, fontSize=size, leading=leading,
                                textColor=color, spaceAfter=after)
            for key, font, size, leading, color, after in [
                ('kicker', BOLD, 9, 12, TEAL, 18), ('title', BOLD, 34, 42, NAVY, 13),
                ('heading', BOLD, 23, 29, NAVY, 13), ('section', BOLD, 13, 18, TEAL, 5),
                ('body', FONT, 10.4, 15.6, NAVY, 12), ('caption', FONT, 8.4, 12.5, SLATE, 14),
                ('card', BOLD, 22, 27, TEAL, 5), ('cell', FONT, 9.0, 12, NAVY, 0),
                ('cell_head', BOLD, 8.5, 11.7, colors.white, 0),
            ]}


def footer(canvas, doc):
    canvas.setStrokeColor(GRID)
    canvas.line(MARGIN, 48, A4[0] - MARGIN, 48)
    canvas.setFont(FONT, 7.8)
    canvas.setFillColor(SLATE)
    canvas.drawString(MARGIN, 30, 'AGRICULTURAL PRICE FORECASTING  /  PROJECT REPORT')
    canvas.drawRightString(A4[0] - MARGIN, 30, str(doc.page))


def build():
    styles = font_styles()
    _, coverage, scores, summary, report = analyze()
    means = summary.pivot(index=['task', 'Model'], columns='metric', values='mean')
    sha = report['historical_prices_sha256']
    destination = ROOT / 'reports' / 'Agricultural_Price_Forecasting_Report.pdf'
    destination.parent.mkdir(exist_ok=True)
    base_pdf = BytesIO()
    doc = SimpleDocTemplate(base_pdf, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=52, bottomMargin=62, title='Agricultural Price Forecasting and Spike Detection',
                            subject='Course project analysis of commodity price records and saved boosting-model results')
    story = []
    positions = []

    def p(content, style='body'):
        return Paragraph(content, styles[style])

    def section(title, content):
        story.extend([p(title, 'section'), p(content)])

    def chart(stem, caption):
        path = ROOT / 'figures' / f'{stem}.svg'
        story.extend([ChartSlot(path, positions), p(caption, 'caption')])

    story.extend([p('COURSE PROJECT  /  APPLIED MACHINE LEARNING', 'kicker'),
                  p('Agricultural Price<br/>Forecasting and<br/>Spike Detection', 'title'),
                  p('Modal-price regression and spike classification for five crops across five Indian states. ' 
                    'The project compares three gradient-boosting model families and packages a Streamlit inference demo.')])
    cards = [[p(value, 'card'), p(label, 'cell')] for value, label in [
        (f'{report["observations"]:,}', 'Observed crop-state-date records'),
        (str(report['series']), 'Commodity-state series'), (str(report['folds']), 'Saved folds per task'),
    ]]
    banner = Table([[items for items in cards]], colWidths=[WIDTH/3]*3)
    banner.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),PALE),('VALIGN',(0,0),(-1,-1),'TOP'),
                                ('LEFTPADDING',(0,0),(-1,-1),12),('TOPPADDING',(0,0),(-1,-1),12),
                                ('BOTTOMPADDING',(0,0),(-1,-1),12)]))
    story.extend([banner, Spacer(1,24)])
    section('Problem', 'Estimate the modal price for a selected crop and state, and explore a separate binary spike score. '
            'The export provides a state-level price series with recorded date, minimum, maximum and modal price.')
    section('Main finding', 'CatBoost led modal-price regression in the supplied seven-fold evaluation, with an average MAE '
            'of <b>83.56</b> and R² of <b>0.930</b>. CatBoost also led mean PR AUC (<b>0.426</b>), while LightGBM '
            'led mean F1 (<b>0.400</b>) and recall (<b>0.467</b>) for spike classification.')
    section('Evidence', 'The dataset, fold-level scores and model files came from the supplied project exports. The metrics '
            'below describe that saved evaluation. The Streamlit app demonstrates inference with the original fold-7 estimators.')
    story.extend([Spacer(1,7), p('DATA SNAPSHOT  /  JANUARY 2016 TO OCTOBER 2025', 'kicker'), PageBreak()])

    story.extend([p('DATA AND FEATURES', 'kicker'), p('Coverage and time-series inputs', 'heading')])
    chart('01_data_coverage', 'Figure 1. Observed date coverage and monthly medians for wheat. Gray cells have no series.')
    section('Source checks', f'The {report["observations"]:,} rows have unique state-crop-date keys, complete fields, '
            'positive finite prices and consistent minimum-modal-maximum ordering. The historical CSV matches the supplied '
            'cleaned file byte for byte. All five Karnataka series end in February 2025.')
    section('Feature design', 'Each saved model expects 41 inputs. The feature code computes lags of 1, 7, 30, 90, 180 '
            'and 365 observations and rolling mean, standard deviation, minimum and maximum over 7, 30 and 90 prior '
            'observations. Calendar terms, commodity/state IDs, recent price levels, momentum, volatility and historical '
            'spreads complete the design. A separate time-gap feature measures elapsed calendar days.')
    section('How to read gaps', f'Observed date coverage ranges from {report["calendar_coverage_low_pct"]:.1f}% to '
            f'{report["calendar_coverage_high_pct"]:.1f}% within each series’ own start and end dates. Gaps could '
            'reflect market schedules or reporting availability. The app uses available records without filling historic dates.')
    story.append(PageBreak())

    story.extend([p('MODEL EVALUATION', 'kicker'), p('Compare error and spike detection', 'heading')])
    chart('02_fold_performance', 'Figure 2. Saved per-fold results for RMSE, R², F1 and PR AUC. Each line shows one model.')
    header = ['Model', 'MAE', 'RMSE', 'R²', 'Recall', 'F1', 'PR AUC']
    rows = []
    for name in MODEL_NAMES:
        reg = means.loc[('regression', name)]
        clf = means.loc[('classification', name)]
        rows.append([name, f'{reg.MAE:.2f}', f'{reg.RMSE:.2f}', f'{reg.R2:.3f}', f'{clf.Recall:.3f}',
                     f'{clf.F1:.3f}', f'{clf.PR_AUC:.3f}'])
    table = Table([[p(value, 'cell_head') for value in header], *[[p(value,'cell') for value in row] for row in rows]],
                  colWidths=[104, 65, 67, 62, 62, 60, WIDTH-420])
    table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),('ROWBACKGROUNDS',(0,1),(-1,-1),[PALE,colors.white]),
                                ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
    story.extend([table, p('Table 1. Unweighted means across seven saved folds. Price error uses source units.', 'caption')])
    cat_reg = scores['regression'].query('Model == "CatBoost" and Fold == 7').iloc[0]
    cat_clf = scores['classification'].query('Model == "CatBoost" and Fold == 7').iloc[0]
    section('Interpreting fold 7', f'CatBoost reached R² {cat_reg.R2:.3f} and PR AUC {cat_clf.PR_AUC:.3f} in '
            'fold 7. The higher fold-7 scores and the wider ranges in Figure 2 make the seven-fold averages the appropriate '
            'summary of the supplied results. LightGBM had higher mean recall and F1 at the documented operating points.')
    story.append(PageBreak())

    story.extend([p('INFERENCE AND REPRODUCIBILITY', 'kicker'), p('What the project reproduces', 'heading')])
    section('Interactive forecasting', 'The Streamlit app uses the two model tasks for each selected state-crop pair. '
            'It builds future rows from historical prices and calendar fields, then carries prior estimates into the next '
            'day of a recursive forecast. Output includes three price estimates, experimental spike scores and a CSV export.')
    section('Model packaging and checks', 'The six supplied fitted estimators were converted to native model formats. '
            'Before and after conversion, outputs matched on 51 historical feature rows per estimator. The app was '
            'exercised across all 17 next-day series selections and a 15-day recursive example. The model manifest '
            'records the feature lists and checksums.')
    section('Limits on interpretation', 'The original training code, fold windows, spike-label construction, operating-point '
            'thresholds, class prevalence and calibration were unavailable. The source export also lacks price denomination and '
            'market-level aggregation metadata. The saved metrics cannot validate the app’s recursive long-horizon estimates. '
            'The next step for independent evaluation would be a chronological backtest with a confirmed target and a persistence baseline.')
    section('Reproduce the portfolio analysis', 'Start from the repository root with Python 3.12. The README describes '
            'the dependency installation and Streamlit entry point. Run <b>python analysis.py</b> to rebuild the fold '
            'summaries and figures. Run <b>python build_report.py</b> after the figure exports exist. The notebook shows '
            'the same analysis and an inference example.')
    story.append(p(f'Data snapshot SHA-256  {sha}', 'caption'))
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    with fitz.open(stream=base_pdf.getvalue(), filetype='pdf') as output:
        for page_number, x, y, height, path in positions:
            page = output[page_number]
            rect = fitz.Rect(x, page.rect.height - y - height, x + WIDTH, page.rect.height - y)
            with fitz.open(path) as svg:
                with fitz.open(stream=svg.convert_to_pdf(), filetype='pdf') as chart_pdf:
                    page.show_pdf_page(rect, chart_pdf, 0)
        output.save(destination, deflate=True, garbage=4)
    print(destination)


if __name__ == '__main__':
    build()
