using System.Windows;

namespace UI.View;

/// <summary>
/// Lightweight splash shown while the backend is being started.
/// </summary>
public partial class StartupWindow : Window
{
    public StartupWindow()
    {
        InitializeComponent();
    }

    /// <summary>Updates the status line. Safe to call from a Progress callback.</summary>
    public void SetStatus(string message)
    {
        StatusText.Text = message;
    }
}
