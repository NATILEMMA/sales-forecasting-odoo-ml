{
    'name': 'Sales Forecasting',
    'version': '17.0.1.0.0',
    'category': 'Sales',
    'summary': 'Sales Forecasting using ML',
    'depends': ['sale'],
    'data': [
        'security/ir.model.access.csv',
        'views/sale_forecast_views.xml',
        'views/menu_views.xml',
    ],
    'installable': True,
    'license': 'LGPL-3',
}
