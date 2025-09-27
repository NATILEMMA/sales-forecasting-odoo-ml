import logging
from dateutil.relativedelta import relativedelta
from odoo import models, fields, api, _
from odoo.exceptions import UserError

_logger = logging.getLogger(__name__)


class SaleForecast(models.Model):
    _name = 'sale.forecast'
    _description = 'Sales Forecast'
    _order = 'create_date desc'

    name = fields.Char(string='Forecast Name', required=True,
        default=lambda self: _('New Forecast'))
    date_from = fields.Date(string='From', required=True,
        default=lambda self: fields.Date.today() - relativedelta(years=1))
    date_to = fields.Date(string='To', required=True,
        default=fields.Date.today)
    forecast_periods = fields.Integer(string='Periods Ahead', default=3)
    granularity = fields.Selection(
        [('weekly', 'Weekly'), ('monthly', 'Monthly')],
        default='monthly', required=True)
    state = fields.Selection(
        [('draft', 'Draft'), ('done', 'Done'), ('failed', 'Failed')],
        default='draft', readonly=True)
    notes = fields.Text(string='Notes')
    line_ids = fields.One2many('sale.forecast.line', 'forecast_id')

    def action_run_forecast(self):
        raise UserError(_('ML pipeline not implemented yet.'))


class SaleForecastLine(models.Model):
    _name = 'sale.forecast.line'
    _description = 'Forecast Line'
    _order = 'date asc'

    forecast_id      = fields.Many2one('sale.forecast', ondelete='cascade', required=True)
    date             = fields.Date()
    is_forecast      = fields.Boolean(default=False)
    actual_revenue   = fields.Float(digits=(16, 2))
    predicted_revenue= fields.Float(digits=(16, 2))
