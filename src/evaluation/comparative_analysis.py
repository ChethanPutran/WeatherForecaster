class WeatherEvaluation:
    def __init__(self):
        self.results = {}
        
    def evaluate_forecasts(self, y_true, predictions_dict):
        """
        Comprehensive evaluation of all models
        """
        from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                                   mean_absolute_percentage_error, r2_score)
        
        metrics = {}
        
        for model_name, y_pred in predictions_dict.items():
            # Basic metrics
            mae = mean_absolute_error(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mape = mean_absolute_percentage_error(y_true, y_pred) * 100
            r2 = r2_score(y_true, y_pred)
            
            # Weather-specific metrics
            bias = np.mean(y_pred - y_true)  # Systematic bias
            std_ratio = np.std(y_pred) / np.std(y_true)  # Variability
            
            # Extreme events detection (threshold = 90th percentile)
            threshold = np.percentile(y_true, 90)
            true_extremes = (y_true > threshold)
            pred_extremes = (y_pred > threshold)
            
            # Confusion matrix for extremes
            tp = np.sum(true_extremes & pred_extremes)
            fp = np.sum(~true_extremes & pred_extremes)
            fn = np.sum(true_extremes & ~pred_extremes)
            
            precision_extreme = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall_extreme = tp / (tp + fn) if (tp + fn) > 0 else 0
            
            metrics[model_name] = {
                'MAE': mae,
                'RMSE': rmse,
                'MAPE': mape,
                'R2': r2,
                'Bias': bias,
                'Std_Ratio': std_ratio,
                'Extreme_Precision': precision_extreme,
                'Extreme_Recall': recall_extreme
            }
        
        return metrics
    
    def plot_comparison(self, y_true, predictions_dict):
        """
        Visual comparison of all models
        """
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Temperature Forecast', 'Error Distribution',
                          'Extreme Events Detection', 'Metrics Comparison')
        )
        
        # Plot 1: Forecast vs Actual
        time = range(len(y_true))
        fig.add_trace(
            go.Scatter(x=time, y=y_true, name='Actual', 
                      line=dict(color='black', width=2)),
            row=1, col=1
        )
        
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        for (name, y_pred), color in zip(predictions_dict.items(), colors):
            fig.add_trace(
                go.Scatter(x=time, y=y_pred, name=name, 
                          line=dict(color=color, width=1)),
                row=1, col=1
            )
        
        # Plot 2: Error distribution
        for (name, y_pred), color in zip(predictions_dict.items(), colors):
            errors = y_pred - y_true
            fig.add_trace(
                go.Histogram(x=errors, name=name, nbinsx=50,
                            marker_color=color, opacity=0.5),
                row=1, col=2
            )
        
        # Plot 3: Extreme events
        threshold = np.percentile(y_true, 90)
        extreme_indices = np.where(y_true > threshold)[0]
        
        fig.add_trace(
            go.Scatter(x=time, y=y_true, mode='lines',
                      line=dict(color='gray', width=1), showlegend=False),
            row=2, col=1
        )
        
        # Mark extreme events
        fig.add_trace(
            go.Scatter(x=extreme_indices, y=y_true[extreme_indices],
                      mode='markers', name='True Extremes',
                      marker=dict(color='red', size=8, symbol='circle')),
            row=2, col=1
        )
        
        # Plot predicted extremes for each model
        for (name, y_pred), color in zip(predictions_dict.items(), colors):
            pred_extremes = np.where(y_pred > threshold)[0]
            fig.add_trace(
                go.Scatter(x=pred_extremes, y=y_pred[pred_extremes],
                          mode='markers', name=f'{name} Pred',
                          marker=dict(color=color, size=6, symbol='x')),
                row=2, col=1
            )
        
        # Plot 4: Metrics comparison
        metrics = self.evaluate_forecasts(y_true, predictions_dict)
        
        metric_names = ['MAE', 'RMSE', 'R2']
        for metric in metric_names:
            values = [metrics[name][metric] for name in predictions_dict.keys()]
            fig.add_trace(
                go.Bar(name=metric, x=list(predictions_dict.keys()), y=values),
                row=2, col=2
            )
        
        fig.update_layout(height=800, showlegend=True, title_text="Weather Model Comparison")
        return fig
    
    def statistical_significance(self, y_true, predictions_dict):
        """
        Test if differences between models are statistically significant
        """
        from scipy import stats
        
        models = list(predictions_dict.keys())
        n_models = len(models)
        
        # Pairwise t-tests
        significance_matrix = np.zeros((n_models, n_models))
        
        for i in range(n_models):
            for j in range(i+1, n_models):
                errors_i = predictions_dict[models[i]] - y_true
                errors_j = predictions_dict[models[j]] - y_true
                
                # Paired t-test
                t_stat, p_value = stats.ttest_rel(errors_i, errors_j)
                
                significance_matrix[i, j] = p_value
                significance_matrix[j, i] = p_value
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=significance_matrix,
            x=models,
            y=models,
            colorscale='RdBu_r',
            zmin=0, zmax=0.1,
            text=np.round(significance_matrix, 3),
            texttemplate='%{text}',
            textfont={"size": 10}
        ))
        
        fig.update_layout(
            title='Statistical Significance (p-values)',
            xaxis_title='Model 1',
            yaxis_title='Model 2'
        )
        
        return significance_matrix, fig