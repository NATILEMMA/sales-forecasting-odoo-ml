import logging
from dateutil.relativedelta import relativedelta
from odoo import models, fields, api, _
from odoo.exceptions import UserError

_logger = logging.getLogger(__name__)

try:
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    _logger.warning('[Sales Forecasting] Run: pip install numpy pandas scikit-learn')


class SaleForecast(models.Model):
    _name = 'sale.forecast'
    _description = 'Sales Forecast'
    _inherit = ['mail.thread', 'mail.activity.mixin']
    _order = 'create_date desc'

    name = fields.Char(string='Forecast Name', required=True, tracking=True,
        default=lambda self: _('New Forecast'))
    date_from = fields.Date(string='Historical Data From', required=True,
        default=lambda self: fields.Date.today() - relativedelta(years=1))
    date_to = fields.Date(string='Historical Data To', required=True,
        default=fields.Date.today)
    forecast_periods = fields.Integer(string='Forecast Periods Ahead', default=3)
    granularity = fields.Selection(
        [('weekly', 'Weekly'), ('monthly', 'Monthly')],
        string='Time Granularity', default='monthly', required=True, tracking=True)
    model_type = fields.Selection(
        [('linear', 'Linear Regression'), ('random_forest', 'Random Forest'), ('auto', 'Auto')],
        string='ML Model', default='auto', required=True)
    product_ids = fields.Many2many('product.product',
        'sale_forecast_product_rel', 'forecast_id', 'product_id',
        string='Filter by Products')
    partner_ids = fields.Many2many('res.partner',
        'sale_forecast_partner_rel', 'forecast_id', 'partner_id',
        string='Filter by Customers')
    state = fields.Selection(
        [('draft', 'Draft'), ('done', 'Completed'), ('failed', 'Failed')],
        default='draft', readonly=True, copy=False, tracking=True)
    rmse  = fields.Float(digits=(16, 2), readonly=True)
    mae   = fields.Float(digits=(16, 2), readonly=True)
    r2    = fields.Float(string='R2 Score', digits=(16, 4), readonly=True)
    model_used    = fields.Char(readonly=True)
    error_message = fields.Text(readonly=True)
    notes         = fields.Text()
    line_ids = fields.One2many('sale.forecast.line', 'forecast_id')
    line_count = fields.Integer(compute='_compute_counts')
    forecast_line_count = fields.Integer(compute='_compute_counts')

    @api.depends('line_ids', 'line_ids.is_forecast')
    def _compute_counts(self):
        for rec in self:
            rec.line_count = len(rec.line_ids)
            rec.forecast_line_count = len(rec.line_ids.filtered('is_forecast'))

    @api.constrains('date_from', 'date_to')
    def _check_dates(self):
        for rec in self:
            if rec.date_from and rec.date_to and rec.date_from >= rec.date_to:
                raise UserError(_("'From' must be earlier than 'To'."))

    def action_reset_to_draft(self):
        self.ensure_one()
        self.line_ids.unlink()
        self.write({'state': 'draft', 'rmse': 0, 'mae': 0, 'r2': 0,
                    'model_used': False, 'error_message': False})

    def action_run_forecast(self):
        self.ensure_one()
        if not ML_AVAILABLE:
            raise UserError(_('Install ML libs: pip install numpy pandas scikit-learn'))
        data = self._get_historical_data()
        _logger.info('Loaded %d periods for forecast', len(data))
        # ML pipeline not yet implemented
        raise UserError(_('ML pipeline coming soon.'))

    def _get_historical_data(self):
        domain = [
            ('order_id.state', 'in', ['sale', 'done']),
            ('order_id.date_order', '>=', fields.Datetime.to_datetime(self.date_from)),
            ('order_id.date_order', '<=', fields.Datetime.to_datetime(self.date_to)),
        ]
        if self.product_ids:
            domain.append(('product_id', 'in', self.product_ids.ids))
        if self.partner_ids:
            domain.append(('order_id.partner_id', 'in', self.partner_ids.ids))
        lines = self.env['sale.order.line'].search(domain)
        if not lines:
            raise UserError(_('No confirmed sales found for the selected period.'))
        records = [{'date': l.order_id.date_order.date(),
                    'qty': l.product_uom_qty,
                    'revenue': l.price_subtotal} for l in lines]
        df = pd.DataFrame(records)
        df['date'] = pd.to_datetime(df['date'])
        period_code = 'M' if self.granularity == 'monthly' else 'W'
        df['period'] = df['date'].dt.to_period(period_code)
        return (df.groupby('period').agg(qty=('qty','sum'), revenue=('revenue','sum'))
                .reset_index().sort_values('period').reset_index(drop=True))

    def _create_features(self, df):
        df = df.copy()
        period_dt = df['period'].dt.to_timestamp()
        df['month']   = period_dt.dt.month
        df['quarter'] = period_dt.dt.quarter
        df['year']    = period_dt.dt.year
        df['sin_month'] = __import__('numpy').sin(2 * 3.14159 * df['month'] / 12)
        df['cos_month'] = __import__('numpy').cos(2 * 3.14159 * df['month'] / 12)
        df['period_index'] = df.index.astype(int)
        return df, ['period_index', 'month', 'quarter', 'year', 'sin_month', 'cos_month']


class SaleForecastLine(models.Model):
    _name = 'sale.forecast.line'
    _description = 'Sales Forecast Line'
    _order = 'date asc'

    forecast_id       = fields.Many2one('sale.forecast', ondelete='cascade',
                                        required=True, index=True)
    period            = fields.Char()
    date              = fields.Date()
    is_forecast       = fields.Boolean(default=False)
    actual_qty        = fields.Float(digits=(16, 2))
    actual_revenue    = fields.Float(digits=(16, 2))
    predicted_qty     = fields.Float(digits=(16, 2))
    predicted_revenue = fields.Float(digits=(16, 2))
    revenue_variance  = fields.Float(compute='_compute_variance', store=True, digits=(16, 2))
    revenue_variance_pct = fields.Float(compute='_compute_variance', store=True, digits=(16, 1))

    @api.depends('actual_revenue', 'predicted_revenue', 'is_forecast')
    def _compute_variance(self):
        for rec in self:
            if rec.is_forecast:
                rec.revenue_variance = rec.revenue_variance_pct = 0.0
            else:
                rec.revenue_variance = rec.actual_revenue - rec.predicted_revenue
                rec.revenue_variance_pct = (
                    rec.revenue_variance / rec.predicted_revenue * 100
                    if rec.predicted_revenue else 0.0)
