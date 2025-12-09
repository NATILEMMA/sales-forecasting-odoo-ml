import logging
from dateutil.relativedelta import relativedelta

from odoo import models, fields, api, _
from odoo.exceptions import UserError

_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional ML dependencies – warn clearly if missing so the user knows
# exactly what pip install command to run.
# ---------------------------------------------------------------------------
try:
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    from sklearn.preprocessing import StandardScaler
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    _logger.warning(
        "[Sales Forecasting] Required ML libraries are NOT installed. "
        "Run:  pip install numpy pandas scikit-learn  then restart Odoo."
    )


class SaleForecast(models.Model):
    _name = 'sale.forecast'
    _description = 'Sales Forecast'
    _inherit = ['mail.thread', 'mail.activity.mixin']
    _order = 'create_date desc'

    # ------------------------------------------------------------------
    # Basic fields
    # ------------------------------------------------------------------
    name = fields.Char(
        string='Forecast Name', required=True, copy=False, tracking=True,
        default=lambda self: _('New Forecast'),
    )
    date_from = fields.Date(
        string='Historical Data From', required=True,
        default=lambda self: fields.Date.today() - relativedelta(years=1),
    )
    date_to = fields.Date(
        string='Historical Data To', required=True,
        default=fields.Date.today,
    )
    forecast_periods = fields.Integer(
        string='Forecast Periods Ahead', default=3,
        help="How many future weeks/months to predict after the historical end date.",
    )
    granularity = fields.Selection(
        selection=[('weekly', 'Weekly'), ('monthly', 'Monthly')],
        string='Time Granularity', default='monthly', required=True, tracking=True,
    )
    model_type = fields.Selection(
        selection=[
            ('linear', 'Linear Regression'),
            ('random_forest', 'Random Forest'),
            ('auto', 'Auto – Best Model'),
        ],
        string='ML Model', default='auto', required=True,
    )
    product_ids = fields.Many2many(
        'product.product',
        'sale_forecast_product_rel', 'forecast_id', 'product_id',
        string='Filter by Products',
        help="Leave empty to include all products.",
    )
    partner_ids = fields.Many2many(
        'res.partner',
        'sale_forecast_partner_rel', 'forecast_id', 'partner_id',
        string='Filter by Customers',
        help="Leave empty to include all customers.",
    )

    # ------------------------------------------------------------------
    # State & ML metrics
    # ------------------------------------------------------------------
    state = fields.Selection(
        selection=[
            ('draft', 'Draft'),
            ('done', 'Completed'),
            ('failed', 'Failed'),
        ],
        string='Status', default='draft', readonly=True, copy=False, tracking=True,
    )
    rmse = fields.Float(string='RMSE', digits=(16, 2), readonly=True)
    mae = fields.Float(string='MAE', digits=(16, 2), readonly=True)
    r2 = fields.Float(string='R² Score', digits=(16, 4), readonly=True)
    model_used = fields.Char(string='Best Model Selected', readonly=True)
    error_message = fields.Text(string='Error Details', readonly=True)
    notes = fields.Text(string='Analysis Notes')

    # ------------------------------------------------------------------
    # Relational
    # ------------------------------------------------------------------
    line_ids = fields.One2many('sale.forecast.line', 'forecast_id', string='Forecast Lines')

    line_count = fields.Integer(string='Total Periods', compute='_compute_counts')
    forecast_line_count = fields.Integer(string='Future Periods', compute='_compute_counts')

    @api.depends('line_ids', 'line_ids.is_forecast')
    def _compute_counts(self):
        for rec in self:
            rec.line_count = len(rec.line_ids)
            rec.forecast_line_count = len(rec.line_ids.filtered('is_forecast'))

    # ------------------------------------------------------------------
    # Constraints
    # ------------------------------------------------------------------
    @api.constrains('date_from', 'date_to')
    def _check_dates(self):
        for rec in self:
            if rec.date_from and rec.date_to and rec.date_from >= rec.date_to:
                raise UserError(_("'Historical Data From' must be earlier than 'Historical Data To'."))

    @api.constrains('forecast_periods')
    def _check_forecast_periods(self):
        for rec in self:
            if rec.forecast_periods < 1:
                raise UserError(_("'Forecast Periods Ahead' must be at least 1."))

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def action_run_forecast(self):
        self.ensure_one()
        if not ML_AVAILABLE:
            raise UserError(_(
                "Required ML libraries are NOT installed on this server.\n\n"
                "Please run the following command and restart Odoo:\n\n"
                "    pip install numpy pandas scikit-learn\n\n"
                "After installation, try running the forecast again."
            ))
        try:
            self.write({'state': 'draft', 'error_message': False})
            self._run_ml_forecast()
            self.message_post(
                body=_("Forecast completed. Model: %s | RMSE: %.2f | R²: %.4f") % (
                    self.model_used, self.rmse, self.r2
                )
            )
        except UserError:
            raise
        except Exception as e:
            self.write({'state': 'failed', 'error_message': str(e)})
            _logger.exception("Sales forecasting pipeline error for record %s", self.name)
            raise UserError(_("Forecasting failed:\n\n%s") % str(e))

    def action_reset_to_draft(self):
        self.ensure_one()
        self.line_ids.unlink()
        self.write({
            'state': 'draft',
            'rmse': 0.0, 'mae': 0.0, 'r2': 0.0,
            'model_used': False, 'error_message': False,
        })

    def action_view_chart(self):
        """Open the forecast lines in graph + pivot view, filtered to this forecast."""
        self.ensure_one()
        return {
            'type': 'ir.actions.act_window',
            'name': _('Forecast Chart – %s') % self.name,
            'res_model': 'sale.forecast.line',
            'view_mode': 'graph,pivot,list',
            'domain': [('forecast_id', '=', self.id)],
            'context': {
                'search_default_group_by_date': 1,
                'graph_measure': 'predicted_revenue',
            },
        }

    # ==================================================================
    # ML Pipeline
    # ==================================================================

    def _get_historical_data(self):
        """
        Query confirmed sale order lines for the configured period/filters,
        aggregate into a DataFrame with one row per period.
        """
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
            raise UserError(_(
                "No confirmed sales found for the selected period and filters.\n"
                "Please extend the date range or remove product/customer filters."
            ))

        records = [
            {
                'date': line.order_id.date_order.date(),
                'qty': line.product_uom_qty,
                'revenue': line.price_subtotal,
            }
            for line in lines
        ]

        df = pd.DataFrame(records)
        df['date'] = pd.to_datetime(df['date'])

        period_code = 'M' if self.granularity == 'monthly' else 'W'
        df['period'] = df['date'].dt.to_period(period_code)

        agg = (
            df.groupby('period')
            .agg(qty=('qty', 'sum'), revenue=('revenue', 'sum'))
            .reset_index()
            .sort_values('period')
            .reset_index(drop=True)
        )
        agg['period_index'] = agg.index.astype(int)
        return agg

    def _create_features(self, df):
        """
        Engineer time-aware features from the aggregated DataFrame.
        Includes cyclical month encoding and lag/rolling features.
        Returns (enriched_df, list_of_feature_column_names).
        """
        df = df.copy()
        period_dt = df['period'].dt.to_timestamp()
        n = len(df)

        df['month'] = period_dt.dt.month
        df['quarter'] = period_dt.dt.quarter
        df['year'] = period_dt.dt.year
        # Cyclical encoding avoids treating December→January as a big jump
        df['sin_month'] = np.sin(2 * np.pi * df['month'] / 12)
        df['cos_month'] = np.cos(2 * np.pi * df['month'] / 12)

        feature_cols = ['period_index', 'month', 'quarter', 'year', 'sin_month', 'cos_month']

        # Lag features capture recent trend momentum
        if n >= 2:
            df['lag_1'] = df['revenue'].shift(1).fillna(df['revenue'].iloc[0])
            feature_cols.append('lag_1')
        if n >= 3:
            df['lag_2'] = df['revenue'].shift(2).fillna(df['revenue'].iloc[0])
            feature_cols.append('lag_2')
        if n >= 4:
            df['rolling_mean_3'] = (
                df['revenue'].shift(1)
                .rolling(3, min_periods=1)
                .mean()
                .fillna(df['revenue'].iloc[0])
            )
            feature_cols.append('rolling_mean_3')

        return df, feature_cols

    def _build_future_feature_row(self, period_dt, period_idx, rev_history, feature_cols):
        """
        Construct one feature vector for a future period, using previously
        predicted values as lag inputs (iterative / recursive forecasting).
        """
        mean_rev = float(np.mean(rev_history)) if rev_history else 0.0
        row = {
            'period_index': period_idx,
            'month': period_dt.month,
            'quarter': (period_dt.month - 1) // 3 + 1,
            'year': period_dt.year,
            'sin_month': float(np.sin(2 * np.pi * period_dt.month / 12)),
            'cos_month': float(np.cos(2 * np.pi * period_dt.month / 12)),
        }
        if 'lag_1' in feature_cols:
            row['lag_1'] = rev_history[-1] if rev_history else mean_rev
        if 'lag_2' in feature_cols:
            row['lag_2'] = rev_history[-2] if len(rev_history) >= 2 else mean_rev
        if 'rolling_mean_3' in feature_cols:
            row['rolling_mean_3'] = float(np.mean(rev_history[-3:])) if rev_history else mean_rev
        return [row[c] for c in feature_cols]

    def _select_best_model(self, X_train, y_train, X_val, y_val, model_type):
        """
        Train candidate models on pre-scaled data, evaluate on validation set,
        return (best_model_name, fitted_model_object, metrics_dict).
        """
        candidates = {}

        if model_type in ('linear', 'auto'):
            m = LinearRegression()
            m.fit(X_train, y_train)
            preds = m.predict(X_val)
            candidates['linear'] = {
                'model': m,
                'rmse': float(np.sqrt(mean_squared_error(y_val, preds))),
                'mae': float(mean_absolute_error(y_val, preds)),
                'r2': float(r2_score(y_val, preds)) if len(y_val) > 1 else 0.0,
            }

        if model_type in ('random_forest', 'auto'):
            m = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            m.fit(X_train, y_train)
            preds = m.predict(X_val)
            candidates['random_forest'] = {
                'model': m,
                'rmse': float(np.sqrt(mean_squared_error(y_val, preds))),
                'mae': float(mean_absolute_error(y_val, preds)),
                'r2': float(r2_score(y_val, preds)) if len(y_val) > 1 else 0.0,
            }

        best_name = min(candidates, key=lambda k: candidates[k]['rmse'])
        best = candidates[best_name]
        metrics = {'rmse': best['rmse'], 'mae': best['mae'], 'r2': best['r2']}
        return best_name, best['model'], metrics

    def _run_ml_forecast(self):
        """
        End-to-end ML pipeline:
          1. Fetch & aggregate historical sales data
          2. Feature engineering
          3. Temporal train/validation split (80/20)
          4. Scale features (fit on train only)
          5. Train revenue & quantity models
          6. Generate in-sample (historical) predictions
          7. Iteratively generate future predictions
          8. Persist all results as sale.forecast.line records
        """
        # --- Step 1: Data ---
        df = self._get_historical_data()
        n = len(df)
        if n < 3:
            raise UserError(_(
                "Not enough data: found only %d %s period(s). "
                "Need at least 3. Please extend the historical date range."
            ) % (n, self.granularity))

        # --- Step 2: Features ---
        df, feature_cols = self._create_features(df)
        X = df[feature_cols].values
        y_rev = df['revenue'].values
        y_qty = df['qty'].values

        # --- Step 3: Temporal split ---
        split = max(2, int(n * 0.8))
        X_train, X_val = X[:split], X[split:]
        y_rev_train, y_rev_val = y_rev[:split], y_rev[split:]
        y_qty_train, y_qty_val = y_qty[:split], y_qty[split:]

        # --- Step 4: Scale features (fit on training data only) ---
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_all_scaled = scaler.transform(X)

        if len(X_val) == 0:
            X_val_scaled = X_train_scaled
            y_rev_val = y_rev_train
            y_qty_val = y_qty_train
        else:
            X_val_scaled = scaler.transform(X_val)

        # --- Step 5: Train models ---
        best_rev_name, model_rev, metrics_rev = self._select_best_model(
            X_train_scaled, y_rev_train, X_val_scaled, y_rev_val, self.model_type,
        )
        _, model_qty, _ = self._select_best_model(
            X_train_scaled, y_qty_train, X_val_scaled, y_qty_val, self.model_type,
        )

        # --- Step 6: In-sample predictions ---
        pred_rev_hist = model_rev.predict(X_all_scaled)
        pred_qty_hist = model_qty.predict(X_all_scaled)

        # --- Step 7: Future predictions (iterative / recursive) ---
        last_period = df['period'].iloc[-1]
        last_idx = int(df['period_index'].iloc[-1])
        rev_history = list(y_rev)   # grows with each predicted value

        future_lines = []
        for i in range(1, self.forecast_periods + 1):
            next_period = last_period + i
            period_dt = next_period.to_timestamp()

            feat_row = self._build_future_feature_row(
                period_dt, last_idx + i, rev_history, feature_cols,
            )
            X_fut_scaled = scaler.transform(np.array([feat_row]))

            pred_rev = max(0.0, float(model_rev.predict(X_fut_scaled)[0]))
            pred_qty = max(0.0, float(model_qty.predict(X_fut_scaled)[0]))

            # Feed prediction back as lag feature for next iteration
            rev_history.append(pred_rev)

            future_lines.append({
                'forecast_id': self.id,
                'period': str(next_period),
                'date': period_dt.date(),
                'actual_qty': 0.0,
                'actual_revenue': 0.0,
                'predicted_qty': pred_qty,
                'predicted_revenue': pred_rev,
                'is_forecast': True,
            })

        # --- Step 8: Persist results ---
        self.line_ids.unlink()

        hist_vals = []
        for pos, row in df.iterrows():
            period_dt = row['period'].to_timestamp()
            hist_vals.append({
                'forecast_id': self.id,
                'period': str(row['period']),
                'date': period_dt.date(),
                'actual_qty': float(row['qty']),
                'actual_revenue': float(row['revenue']),
                'predicted_qty': max(0.0, float(pred_qty_hist[pos])),
                'predicted_revenue': max(0.0, float(pred_rev_hist[pos])),
                'is_forecast': False,
            })

        self.env['sale.forecast.line'].create(hist_vals + future_lines)

        model_label = {
            'linear': 'Linear Regression',
            'random_forest': 'Random Forest',
        }.get(best_rev_name, best_rev_name)

        self.write({
            'state': 'done',
            'rmse': metrics_rev['rmse'],
            'mae': metrics_rev['mae'],
            'r2': metrics_rev['r2'],
            'model_used': model_label,
            'error_message': False,
        })


class SaleForecastLine(models.Model):
    _name = 'sale.forecast.line'
    _description = 'Sales Forecast Line'
    _order = 'date asc'

    forecast_id = fields.Many2one(
        'sale.forecast', string='Forecast', ondelete='cascade', required=True, index=True,
    )
    period = fields.Char(string='Period')
    date = fields.Date(string='Date')
    is_forecast = fields.Boolean(
        string='Future Forecast', default=False,
        help="True = predicted future period | False = historical in-sample fit",
    )

    # Actuals (populated for historical rows)
    actual_qty = fields.Float(string='Actual Qty', digits=(16, 2))
    actual_revenue = fields.Float(string='Actual Revenue', digits=(16, 2))

    # Predictions (populated for all rows)
    predicted_qty = fields.Float(string='Predicted Qty', digits=(16, 2))
    predicted_revenue = fields.Float(string='Predicted Revenue', digits=(16, 2))

    # Computed variance (only meaningful for historical rows)
    revenue_variance = fields.Float(
        string='Variance (Revenue)', compute='_compute_variance', store=True, digits=(16, 2),
    )
    revenue_variance_pct = fields.Float(
        string='Variance %', compute='_compute_variance', store=True, digits=(16, 1),
    )

    @api.depends('actual_revenue', 'predicted_revenue', 'is_forecast')
    def _compute_variance(self):
        for rec in self:
            if rec.is_forecast:
                rec.revenue_variance = 0.0
                rec.revenue_variance_pct = 0.0
            else:
                rec.revenue_variance = rec.actual_revenue - rec.predicted_revenue
                if rec.predicted_revenue:
                    rec.revenue_variance_pct = (
                        rec.revenue_variance / rec.predicted_revenue * 100
                    )
                else:
                    rec.revenue_variance_pct = 0.0
