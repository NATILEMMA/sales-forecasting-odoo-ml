{
    'name': 'Sales Forecasting ML',
    'version': '17.0.1.0.0',
    'category': 'Sales',
    'summary': 'AI-Powered Sales Forecasting using Machine Learning',
    'description': """
Sales Forecasting using Machine Learning
========================================
Predict future monthly or weekly revenue using historical Odoo sales data.
Supports Linear Regression and Random Forest with auto model selection.
    """,
    'author': 'Custom Development',
    'depends': ['sale', 'mail'],
    'data': [
        'security/ir.model.access.csv',
        'views/sale_forecast_views.xml',
        'views/menu_views.xml',
    ],
    'installable': True,
    'application': False,
    'license': 'LGPL-3',
}
