import { useState } from "react";

function Register({ onRegister, switchToLogin }) {
  const [formData, setFormData] = useState({
    name: "",
    email: "",
    password: "",
    confirmPassword: "",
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

    if (!formData.name.trim() || !formData.email.trim() || !formData.password.trim()) {
      setError("Please fill in all required fields.");
      return;
    }

    if (formData.password !== formData.confirmPassword) {
      setError("Passwords do not match.");
      return;
    }

    const user = {
      name: formData.name,
      email: formData.email,
    };

    setError("");
    onRegister(user);
  };

  return (
    <div className="auth-card">
      <div className="auth-header">
        <span className="auth-badge">Create account</span>
        <h2>Register</h2>
      </div>

      <form onSubmit={handleSubmit} className="auth-form">
        <label>
          Full Name
          <input
            type="text"
            name="name"
            value={formData.name}
            onChange={handleChange}
            placeholder="Your full name"
          />
        </label>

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
            placeholder="Create a password"
          />
        </label>

        <label>
          Confirm Password
          <input
            type="password"
            name="confirmPassword"
            value={formData.confirmPassword}
            onChange={handleChange}
            placeholder="Repeat your password"
          />
        </label>

        {error && <div className="auth-error">{error}</div>}

        <button type="submit" className="auth-button primary">
          Register
        </button>
      </form>

      <p className="auth-footer">
        Already have an account?{" "}
        <button type="button" className="text-button" onClick={switchToLogin}>
          Login here
        </button>
      </p>
    </div>
  );
}

export default Register;
