import { useState } from "react";

function Login({ onLogin, switchToRegister }) {
  const [formData, setFormData] = useState({
    email: "",
    password: "",
  });
  const [error, setError] = useState("");

  const handleChange = (event) => {
    const { name, value } = event.target;
    setFormData((previousFormData) => ({
      ...previousFormData,
      [name]: value,
    }));
  };

  const handleSubmit = (event) => {
    event.preventDefault();

    if (!formData.email.trim() || !formData.password.trim()) {
      setError("Please enter your email and password.");
      return;
    }

    const user = {
      name: formData.email.split("@")[0],
      email: formData.email,
    };

    setError("");
    onLogin(user);
  };

  return (
    <div className="auth-card">
      <div className="auth-header">
        <span className="auth-badge">Secure access</span>
        <h2>Login</h2>
      </div>

      <form onSubmit={handleSubmit} className="auth-form">
        <label>
          Email
          <input
            type="email"
            name="email"
            value={formData.email}
            onChange={handleChange}
            placeholder="you@example.com"
          />
        </label>

        <label>
          Password
          <input
            type="password"
            name="password"
            value={formData.password}
            onChange={handleChange}
            placeholder="Enter your password"
          />
        </label>

        {error && <div className="auth-error">{error}</div>}

        <button type="submit" className="auth-button primary">
          Login
        </button>
      </form>

      <p className="auth-footer">
        Don&apos;t have an account?{" "}
        <button type="button" className="text-button" onClick={switchToRegister}>
          Register here
        </button>
      </p>
    </div>
  );
}

export default Login;
